"""
Module 3: Official IC-Light Generative Relighting Engine & 3D-SH Physically-Guided Relighting
DIP 2026 Final Project (Question 2: Portrait Relighting)

Supports both official IC-Light architectures completely offline on NVIDIA TITAN Xp (Pascal sm_61):
  1. `fbc` (12-channel UNet: noisy_latent + fg_latent + bg_latent, `iclight_sd15_fbc.safetensors`)
     Used for the off-the-shelf "Vanilla IC-Light (2D BG)" baseline.
  2. `fc`  (8-channel UNet: noisy_latent + fg_latent, `iclight_sd15_fc.safetensors`)
     - In "Vanilla IC-Light (2D Ramp)" baseline (for directional lighting like POLAR):
       uses off-the-shelf 1D linear brightness ramp as initial latent.
     - In "3D-SH Physically-Guided IC-Light (Ours Module 2+3)":
       injects our Stage-2 $4\pi$-sphere 3D Normal-SH Relit Prior Composite directly as
       the initial latent structure & lighting guide, locking onto the true 3D light
       direction and full-sphere color temperature while synthesizing realistic skin
       specular highlights, deep shadows, and hair rim lights!

Note on TITAN Xp (sm_61):
  Uses native `torch.float32` across TextEncoder, VAE (with tiling & slicing), and UNet
  to avoid Pascal bfloat16/fp16 incompatibilities and NaNs.
"""

from __future__ import annotations
import math
import os
from typing import Literal, Optional
import cv2
import numpy as np
from PIL import Image
import safetensors.torch as sf
import torch
from diffusers import (
    AutoencoderKL,
    DPMSolverMultistepScheduler,
    StableDiffusionImg2ImgPipeline,
    StableDiffusionPipeline,
    UNet2DConditionModel,
)
from diffusers.models.attention_processor import AttnProcessor2_0
from transformers import CLIPTextModel, CLIPTokenizer


def _numpy2pytorch_127(imgs: list[np.ndarray]) -> torch.Tensor:
    """Official IC-Light normalization where pixel value 127 maps strictly to 0.0."""
    h = torch.from_numpy(np.stack(imgs, axis=0)).float() / 127.0 - 1.0
    return h.movedim(-1, 1)


def _pytorch2numpy_uint8(imgs: torch.Tensor) -> list[np.ndarray]:
    out = []
    for x in imgs:
        y = x.movedim(0, -1) * 127.5 + 127.5
        out.append(y.detach().float().cpu().numpy().clip(0, 255).astype(np.uint8))
    return out


def make_grey127_foreground(rgb_uint8: np.ndarray, alpha: np.ndarray) -> np.ndarray:
    """Place foreground onto strict grey-127 canvas expected by IC-Light's VAE conditioning."""
    a3 = np.clip(alpha.astype(np.float32), 0.0, 1.0)[..., None]
    fg_127 = 127.0 + (rgb_uint8.astype(np.float32) - 127.0) * a3
    return np.clip(np.round(fg_127), 0, 255).astype(np.uint8)


class ICLightEngine:
    """Offline float32 IC-Light wrapper supporting `fc` (8-ch) and `fbc` (12-ch) modes."""

    def __init__(
        self,
        mode: Literal["fc", "fbc"] = "fc",
        weights_root: str = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'weights'),
        device: str = "cuda",
    ) -> None:
        self.mode = mode
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        sd15_dir = os.path.join(weights_root, "realistic-vision-v51")
        ic_fname = "iclight_sd15_fc.safetensors" if mode == "fc" else "iclight_sd15_fbc.safetensors"
        ic_path = os.path.join(weights_root, "ic-light", ic_fname)

        self.tokenizer = CLIPTokenizer.from_pretrained(sd15_dir, subfolder="tokenizer", local_files_only=True)
        self.text_encoder = CLIPTextModel.from_pretrained(
            sd15_dir, subfolder="text_encoder", local_files_only=True, use_safetensors=True
        )
        self.vae = AutoencoderKL.from_pretrained(
            sd15_dir, subfolder="vae", local_files_only=True, use_safetensors=True
        )
        self.unet = UNet2DConditionModel.from_pretrained(
            sd15_dir, subfolder="unet", local_files_only=True, use_safetensors=True
        )

        in_ch = 8 if mode == "fc" else 12
        with torch.no_grad():
            new_conv_in = torch.nn.Conv2d(
                in_ch,
                self.unet.conv_in.out_channels,
                self.unet.conv_in.kernel_size,
                self.unet.conv_in.stride,
                self.unet.conv_in.padding,
            )
            new_conv_in.weight.zero_()
            new_conv_in.weight[:, :4, :, :].copy_(self.unet.conv_in.weight)
            new_conv_in.bias = self.unet.conv_in.bias
            self.unet.conv_in = new_conv_in

        # Merge IC-Light weight offsets onto Realistic Vision V5.1 UNet
        sd_offset = sf.load_file(ic_path)
        sd_origin = self.unet.state_dict()
        sd_merged = {k: sd_origin[k].float() + sd_offset[k].float() for k in sd_origin.keys()}
        self.unet.load_state_dict(sd_merged, strict=True)
        del sd_offset, sd_origin, sd_merged

        # Hook UNet forward to concatenate foreground (& background) latents
        unet_orig_fwd = self.unet.forward

        def hooked_unet_forward(sample, timestep, encoder_hidden_states, **kwargs):
            ca_kwargs = kwargs.get("cross_attention_kwargs") or {}
            c_concat = ca_kwargs["concat_conds"].to(sample)
            if sample.shape[0] > c_concat.shape[0]:
                c_concat = torch.cat([c_concat] * (sample.shape[0] // c_concat.shape[0]), dim=0)
            new_sample = torch.cat([sample, c_concat], dim=1)
            new_kwargs = dict(kwargs)
            new_kwargs["cross_attention_kwargs"] = {}
            return unet_orig_fwd(new_sample, timestep, encoder_hidden_states, **new_kwargs)

        self.unet.forward = hooked_unet_forward

        # Move to GPU in float32 with memory-efficient attention & tiled VAE
        self.text_encoder = self.text_encoder.to(device=self.device, dtype=torch.float32).eval()
        self.vae = self.vae.to(device=self.device, dtype=torch.float32).eval()
        self.unet = self.unet.to(device=self.device, dtype=torch.float32).eval()
        self.unet.set_attn_processor(AttnProcessor2_0())
        self.vae.set_attn_processor(AttnProcessor2_0())
        self.vae.enable_tiling()
        self.vae.enable_slicing()

        scheduler = DPMSolverMultistepScheduler(
            num_train_timesteps=1000,
            beta_start=0.00085,
            beta_end=0.012,
            algorithm_type="sde-dpmsolver++",
            use_karras_sigmas=True,
            steps_offset=1,
        )

        self.t2i_pipe = StableDiffusionPipeline(
            vae=self.vae,
            text_encoder=self.text_encoder,
            tokenizer=self.tokenizer,
            unet=self.unet,
            scheduler=scheduler,
            safety_checker=None,
            requires_safety_checker=False,
            feature_extractor=None,
            image_encoder=None,
        )
        self.i2i_pipe = StableDiffusionImg2ImgPipeline(
            vae=self.vae,
            text_encoder=self.text_encoder,
            tokenizer=self.tokenizer,
            unet=self.unet,
            scheduler=scheduler,
            safety_checker=None,
            requires_safety_checker=False,
            feature_extractor=None,
            image_encoder=None,
        )
        self.t2i_pipe.set_progress_bar_config(disable=True)
        self.i2i_pipe.set_progress_bar_config(disable=True)

    @torch.inference_mode()
    def _encode_prompt_inner(self, txt: str) -> torch.Tensor:
        max_len = self.tokenizer.model_max_length
        chunk_len = max_len - 2
        id_start = self.tokenizer.bos_token_id
        id_end = self.tokenizer.eos_token_id
        tokens = self.tokenizer(txt, truncation=False, add_special_tokens=False)["input_ids"]
        if not tokens:
            tokens = [id_end]
        chunks = [[id_start] + tokens[i : i + chunk_len] + [id_end] for i in range(0, len(tokens), chunk_len)]
        chunks = [ck[:max_len] if len(ck) >= max_len else ck + [id_end] * (max_len - len(ck)) for ck in chunks]
        token_ids = torch.tensor(chunks, device=self.device, dtype=torch.int64)
        return self.text_encoder(token_ids).last_hidden_state

    @torch.inference_mode()
    def encode_prompt_pair(self, positive_prompt: str, negative_prompt: str):
        c = self._encode_prompt_inner(positive_prompt)
        uc = self._encode_prompt_inner(negative_prompt)
        max_count = max(len(c), len(uc))
        c = torch.cat([c] * int(math.ceil(max_count / len(c))), dim=0)[:max_count]
        uc = torch.cat([uc] * int(math.ceil(max_count / len(uc))), dim=0)[:max_count]
        c = torch.cat([p[None, ...] for p in c], dim=1)
        uc = torch.cat([p[None, ...] for p in uc], dim=1)
        return c, uc

    @torch.inference_mode()
    def _encode_concat_conds(self, imgs_uint8: list[np.ndarray]) -> torch.Tensor:
        t = _numpy2pytorch_127(imgs_uint8).to(device=self.device, dtype=torch.float32)
        lat = self.vae.encode(t).latent_dist.mode() * self.vae.config.scaling_factor
        if len(imgs_uint8) > 1:
            lat = torch.cat([c[None, ...] for c in lat], dim=1)
        return lat

    @torch.inference_mode()
    def relight_fc(
        self,
        fg_127_uint8: np.ndarray,
        init_guide_uint8: Optional[np.ndarray],
        prompt: str = "portrait photography, soft studio lighting, natural skin texture, detailed face",
        a_prompt: str = "best quality",
        n_prompt: str = "lowres, bad anatomy, plastic skin, overexposed, worst quality",
        lowres_size: int = 512,
        highres_size: int = 768,
        steps: int = 22,
        cfg: float = 2.0,
        lowres_denoise: float = 0.75,
        highres_denoise: float = 0.42,
        seed: int = 12345,
    ) -> np.ndarray:
        """
        Run foreground-conditioned IC-Light (`fc`), optionally guided by an initial lighting image
        (such as our 3D Surface-Normal Spherical Harmonics Relit Prior or a 2D ramp).
        Returns sRGB uint8 image at `highres_size x highres_size`.
        """
        assert self.mode == "fc", "relight_fc requires mode='fc'"
        orig_h, orig_w = fg_127_uint8.shape[:2]
        rng = torch.Generator(device=self.device).manual_seed(int(seed))
        conds, unconds = self.encode_prompt_pair(f"{prompt}, {a_prompt}", n_prompt)

        fg_low = np.array(Image.fromarray(fg_127_uint8).resize((lowres_size, lowres_size), Image.LANCZOS))
        concat_low = self._encode_concat_conds([fg_low])

        if init_guide_uint8 is None:
            latents = self.t2i_pipe(
                prompt_embeds=conds,
                negative_prompt_embeds=unconds,
                width=lowres_size,
                height=lowres_size,
                num_inference_steps=steps,
                generator=rng,
                output_type="latent",
                guidance_scale=cfg,
                cross_attention_kwargs={"concat_conds": concat_low},
            ).images / self.vae.config.scaling_factor
        else:
            bg_low = np.array(Image.fromarray(init_guide_uint8).resize((lowres_size, lowres_size), Image.LANCZOS))
            bg_lat = self._encode_concat_conds([bg_low])
            latents = self.i2i_pipe(
                image=bg_lat,
                strength=lowres_denoise,
                prompt_embeds=conds,
                negative_prompt_embeds=unconds,
                width=lowres_size,
                height=lowres_size,
                num_inference_steps=max(steps, int(round(steps / lowres_denoise))),
                generator=rng,
                output_type="latent",
                guidance_scale=cfg,
                cross_attention_kwargs={"concat_conds": concat_low},
            ).images / self.vae.config.scaling_factor

        low_px = _pytorch2numpy_uint8(self.vae.decode(latents).sample)[0]
        if highres_size <= lowres_size:
            return cv2.resize(low_px, (orig_w, orig_h), interpolation=cv2.INTER_LANCZOS4)

        up_px = np.array(Image.fromarray(low_px).resize((highres_size, highres_size), Image.LANCZOS))
        up_lat = self._encode_concat_conds([up_px])
        fg_hi = np.array(Image.fromarray(fg_127_uint8).resize((highres_size, highres_size), Image.LANCZOS))
        concat_hi = self._encode_concat_conds([fg_hi])

        latents_hi = self.i2i_pipe(
            image=up_lat,
            strength=highres_denoise,
            prompt_embeds=conds,
            negative_prompt_embeds=unconds,
            width=highres_size,
            height=highres_size,
            num_inference_steps=max(12, int(round(steps / max(highres_denoise, 0.25)))),
            generator=rng,
            output_type="latent",
            guidance_scale=cfg,
            cross_attention_kwargs={"concat_conds": concat_hi},
        ).images / self.vae.config.scaling_factor

        hi_px = _pytorch2numpy_uint8(self.vae.decode(latents_hi).sample)[0]
        return cv2.resize(hi_px, (orig_w, orig_h), interpolation=cv2.INTER_LANCZOS4)

    @torch.inference_mode()
    def relight_fbc(
        self,
        fg_127_uint8: np.ndarray,
        bg_uint8: np.ndarray,
        prompt: str = "portrait photography, natural indoor illumination, detailed face",
        a_prompt: str = "best quality",
        n_prompt: str = "lowres, bad anatomy, plastic skin, worst quality",
        lowres_size: int = 512,
        highres_size: int = 768,
        steps: int = 20,
        cfg: float = 7.0,
        highres_denoise: float = 0.45,
        seed: int = 12345,
    ) -> np.ndarray:
        """
        Run official foreground+background-conditioned IC-Light (`fbc`, 12-ch UNet)
        representing the standard off-the-shelf 2D-background relighting baseline.
        """
        assert self.mode == "fbc", "relight_fbc requires mode='fbc'"
        orig_h, orig_w = fg_127_uint8.shape[:2]
        rng = torch.Generator(device=self.device).manual_seed(int(seed))
        conds, unconds = self.encode_prompt_pair(f"{prompt}, {a_prompt}", n_prompt)

        fg_low = np.array(Image.fromarray(fg_127_uint8).resize((lowres_size, lowres_size), Image.LANCZOS))
        bg_low = np.array(Image.fromarray(bg_uint8).resize((lowres_size, lowres_size), Image.LANCZOS))
        concat_low = self._encode_concat_conds([fg_low, bg_low])

        latents = self.t2i_pipe(
            prompt_embeds=conds,
            negative_prompt_embeds=unconds,
            width=lowres_size,
            height=lowres_size,
            num_inference_steps=steps,
            generator=rng,
            output_type="latent",
            guidance_scale=cfg,
            cross_attention_kwargs={"concat_conds": concat_low},
        ).images / self.vae.config.scaling_factor

        low_px = _pytorch2numpy_uint8(self.vae.decode(latents).sample)[0]
        if highres_size <= lowres_size:
            return cv2.resize(low_px, (orig_w, orig_h), interpolation=cv2.INTER_LANCZOS4)

        up_px = np.array(Image.fromarray(low_px).resize((highres_size, highres_size), Image.LANCZOS))
        up_lat = self._encode_concat_conds([up_px])
        fg_hi = np.array(Image.fromarray(fg_127_uint8).resize((highres_size, highres_size), Image.LANCZOS))
        bg_hi = np.array(Image.fromarray(bg_uint8).resize((highres_size, highres_size), Image.LANCZOS))
        concat_hi = self._encode_concat_conds([fg_hi, bg_hi])

        latents_hi = self.i2i_pipe(
            image=up_lat,
            strength=highres_denoise,
            prompt_embeds=conds,
            negative_prompt_embeds=unconds,
            width=highres_size,
            height=highres_size,
            num_inference_steps=max(12, int(round(steps / max(highres_denoise, 0.25)))),
            generator=rng,
            output_type="latent",
            guidance_scale=cfg,
            cross_attention_kwargs={"concat_conds": concat_hi},
        ).images / self.vae.config.scaling_factor

        hi_px = _pytorch2numpy_uint8(self.vae.decode(latents_hi).sample)[0]
        return cv2.resize(hi_px, (orig_w, orig_h), interpolation=cv2.INTER_LANCZOS4)
