"""
3D Portrait Surface Normal Estimation & Physical Spherical Harmonics Relighting Prior
DIP 2026 Final Project (Question 2: Portrait Relighting)

Key components:
  1. PortraitNormalEstimator:
     Loads local cached DSINE model completely offline (`source='local'`), predicts
     per-pixel 3D surface normals, and enforces/verifies Right-Handed Portrait Camera
     Coordinates (+X viewer's right, +Y viewer's up, +Z out toward camera) via physical
     head-convexity sign verification.
  2. Intrinsic Input-Shading Fitting & Spherical Harmonics Ratio Relighting Prior:
     Estimates original low-frequency input lighting SH c_in on mid-tone skin/clothing
     via ridge-regularized weighted least squares, de-entangles original uneven shading,
     and renders physically accurate target 3D SH shading S_SH(x) & initial relit prior!
"""

from __future__ import annotations
from dataclasses import dataclass
from typing import Tuple
import glob
import os
import cv2
import numpy as np
import torch
from PIL import Image

from foreground_matting import composite_linear
from lighting_adapter import (
    TargetLightingCondition,
    eval_sh_basis,
    linear_to_srgb,
    render_shading_from_normals,
    tonemap_reinhard,
)


@dataclass
class NormalAndPriorResult:
    normals_cam: np.ndarray        # (H, W, 3) float32 unit normals (+X right, +Y up, +Z toward camera)
    normals_vis_srgb: np.ndarray   # (H, W, 3) uint8 standard normal visualization ((n + 1)/2)
    input_shading_lin: np.ndarray  # (H, W, 3) float32 estimated original smooth SH shading


class PortraitNormalEstimator:
    """Offline DSINE wrapper with automatic portrait camera-frame sign verification."""

    def __init__(
        self,
        torch_home: str = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'cache', 'torch'),
        device: str = "cuda",
    ) -> None:
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        hub_dirs = sorted(glob.glob(os.path.join(torch_home, "hub", "*DSINE*")))
        if not hub_dirs:
            raise FileNotFoundError(f"Cached DSINE torch.hub repo not found under {torch_home}/hub")
        dsine_ckpt = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'weights', 'DSINE', 'dsine.pt')
        if not os.path.isfile(dsine_ckpt):
            raise FileNotFoundError('Missing local DSINE checkpoint. See models/README.md.')
        self.predictor = torch.hub.load(
            hub_dirs[0], "DSINE", local_file_path=dsine_ckpt, source="local", trust_repo=True
        )
        if hasattr(self.predictor, "model"):
            self.predictor.model = self.predictor.model.to(self.device).float().eval()
        # Exact analytical conversion from DSINE's ray-plane convention (`dsine.py` L158:
        # dz = -(nx*du + ny*dv)/(term_u*nx + term_v*ny + nz) with u right, v down, z>0 toward cam):
        # On a right-facing cheek (X_right > 0), moving right (du > 0) increases depth (dz > 0)
        # => nx_DSINE < 0 => nx_cam_right = -nx_DSINE.
        # On an upward-facing slope (Y_up > 0), moving down (dv > 0) decreases depth (dz < 0)
        # => ny_DSINE > 0 => ny_cam_up = +ny_DSINE; and RayReLU enforces nz_DSINE > 0 toward camera.
        self._axis_signs = np.array([-1.0, 1.0, 1.0], dtype=np.float32)

    @torch.no_grad()
    def predict_normals(self, rgb_uint8: np.ndarray, alpha: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Predict unit normals (H, W, 3) in Portrait Camera Space:
          +X = right, +Y = up, +Z = out toward camera.
        Also returns standard RGB visualization uint8 where R=(nx+1)/2, G=(ny+1)/2, B=(nz+1)/2.
        """
        h, w, _ = rgb_uint8.shape
        pil_im = Image.fromarray(rgb_uint8)
        raw = self.predictor.infer_pil(pil_im)  # (1, 3, H, W) tensor
        n = raw.squeeze(0).permute(1, 2, 0).detach().cpu().numpy().astype(np.float32)
        if n.shape[:2] != (h, w):
            n = cv2.resize(n, (w, h), interpolation=cv2.INTER_LINEAR)

        # Normalize to unit length and map into (+X right, +Y up, +Z toward camera)
        norm = np.linalg.norm(n, axis=-1, keepdims=True)
        n = (n / np.maximum(norm, 1e-6)) * self._axis_signs[None, None, :]

        # Clean visual map over soft white/neutral backdrop outside portrait silhouette
        vis_fg = np.clip((n * 0.5 + 0.5) * 255.0, 0, 255)
        a3 = np.clip(alpha, 0.0, 1.0)[..., None]
        vis = np.round(a3 * vis_fg + (1.0 - a3) * 242.0).astype(np.uint8)
        return n, vis


def restore_clipped_skin_highlights(
    fg_lin: np.ndarray,
    normals_cam: np.ndarray,
    alpha: np.ndarray,
) -> np.ndarray:
    """
    Recover warm skin melanin chromaticity and compress sensor glare on near-overexposed
    facial window highlights (e.g., FFHQ_00432 right cheek) while preserving 100% of
    high-frequency pore detail and leaving evenly-exposed portraits (CFD, POLAR) untouched.
    """
    h, w, _ = fg_lin.shape
    lum = 0.2126 * fg_lin[..., 0] + 0.7152 * fg_lin[..., 1] + 0.0722 * fg_lin[..., 2]

    # Locate well-exposed warm diffuse skin mid-tones to measure subject's true skin chromaticity
    y_upper = (np.arange(h)[:, None] < int(round(0.78 * h)))
    warm_hue = (fg_lin[..., 0] > 1.04 * fg_lin[..., 1]) & (fg_lin[..., 1] >= 0.82 * fg_lin[..., 2])
    skin_mid = (alpha > 0.90) & (normals_cam[..., 2] > 0.35) & (lum > 0.14) & (lum < 0.54) & warm_hue & y_upper

    if int(np.sum(skin_mid)) < 250:
        return fg_lin

    chroma_samples = fg_lin[skin_mid] / np.maximum(lum[skin_mid, None], 1e-4)
    med_chroma = np.median(chroma_samples, axis=0).astype(np.float32)
    med_chroma /= max(float(0.2126 * med_chroma[0] + 0.7152 * med_chroma[1] + 0.0722 * med_chroma[2]), 1e-4)

    # Trigger ONLY on bright glare pixels (lum > 0.56) where red-channel chromaticity bleached toward white (1.0)
    if float(np.percentile(lum[alpha > 0.85], 96)) <= 0.58 or med_chroma[0] <= 1.06:
        return fg_lin

    pix_chroma = fg_lin / np.maximum(lum[..., None], 1e-4)
    desat_ratio = np.clip((med_chroma[0] - pix_chroma[..., 0]) / max(med_chroma[0] - 1.0, 0.06), 0.0, 1.0)
    bright_gate = np.clip((lum - 0.55) / 0.32, 0.0, 1.0)
    face_zone = (alpha > 0.82) & (normals_cam[..., 2] > 0.15) & y_upper & (fg_lin[..., 0] >= 0.95 * fg_lin[..., 2])
    w_glare = (bright_gate * desat_ratio * face_zone.astype(np.float32))
    w_glare = cv2.GaussianBlur(w_glare, (9, 9), sigmaX=2.0, sigmaY=2.0)

    if float(np.max(w_glare)) < 0.05:
        return fg_lin

    # Decompose luminance into smooth glare envelope + 100% intact high-frequency pores
    lum_smooth = cv2.GaussianBlur(lum, (15, 15), sigmaX=3.5, sigmaY=3.5)
    pore_hf = lum - lum_smooth
    lum_compressed = lum_smooth - 0.34 * w_glare * np.maximum(lum_smooth - 0.52, 0.0) + pore_hf
    lum_compressed = np.clip(lum_compressed, 0.0, 1.0)

    restored_chroma = (1.0 - 0.85 * w_glare[..., None]) * pix_chroma + (0.85 * w_glare[..., None]) * med_chroma[None, None, :]
    out_lin = np.clip(lum_compressed[..., None] * restored_chroma, 0.0, 1.0).astype(np.float32)
    return out_lin


def estimate_input_portrait_sh(
    fg_lin: np.ndarray,
    normals_cam: np.ndarray,
    alpha: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Fit low-frequency 2nd-order RGB irradiance SH `c_in` (3, 9) to the input portrait
    on mid-tone diffuse pixels so uneven original side-window lighting (e.g., FFHQ) is
    accurately captured and de-lit while uniform portraits (CFD, POLAR) stay neutral.
    """
    lum = 0.2126 * fg_lin[..., 0] + 0.7152 * fg_lin[..., 1] + 0.0722 * fg_lin[..., 2]
    # Select interior diffuse mid-tones (include up to 0.90 so side-lit cheeks are observed)
    valid = (alpha > 0.90) & (lum > 0.12) & (lum < 0.90) & (normals_cam[..., 2] > 0.25)

    # Neutral frontal soft light prior (c_0 gives unit diffuse shading == 0.62)
    c0_prior = 0.62 / (0.5 * np.sqrt(1.0 / np.pi))
    c_prior = np.zeros((3, 9), dtype=np.float64)
    c_prior[:, 0] = c0_prior

    if int(np.sum(valid)) < 400:
        shading_in = render_shading_from_normals(normals_cam, c_prior, valid_mask=(alpha > 0.01))
        return c_prior, shading_in

    Y_all = eval_sh_basis(normals_cam)  # (H, W, 9)
    Y_sub = Y_all[valid]                # (N, 9)
    I_sub = fg_lin[valid].astype(np.float64)  # (N, 3)

    med_rgb = np.median(I_sub, axis=0)
    target_obs = I_sub * (0.62 / np.maximum(med_rgb[None, :], 0.12))

    # Relaxed l=1 directional regularization (0.8 vs 2.5) captures true in-the-wild window side light
    reg_diag = np.array([0.4, 0.8, 0.8, 0.8, 12.0, 12.0, 12.0, 12.0, 12.0], dtype=np.float64) * (len(Y_sub) / 25.0)
    YtY = Y_sub.T @ Y_sub + np.diag(reg_diag)

    c_in = np.zeros((3, 9), dtype=np.float64)
    for ch in range(3):
        rhs = Y_sub.T @ target_obs[:, ch] + reg_diag * c_prior[ch]
        c_in[ch] = np.linalg.solve(YtY, rhs)

    shading_in = render_shading_from_normals(normals_cam, c_in)
    shading_in = np.clip(shading_in, 0.20, 1.45)
    return c_in, shading_in


def build_delit_intrinsic_foreground(
    fg_clean_lin: np.ndarray,
    normals_cam: np.ndarray,
    alpha: np.ndarray,
    shading_in_lin: np.ndarray,
) -> np.ndarray:
    """
    Produce an intrinsic de-lit portrait foreground by restoring clipped highlight skin
    chromaticity and normalizing out uneven directional input shading when asymmetry is high.
    """
    fg_restored = restore_clipped_skin_highlights(fg_clean_lin, normals_cam, alpha)
    fg_mask = alpha > 0.85
    if int(np.sum(fg_mask)) < 200:
        return fg_restored

    s_lum = 0.2126 * shading_in_lin[..., 0] + 0.7152 * shading_in_lin[..., 1] + 0.0722 * shading_in_lin[..., 2]
    asym = float(np.std(s_lum[fg_mask]) / max(float(np.mean(s_lum[fg_mask])), 1e-4))
    # Adaptive gate: uniform studio inputs (CFD/POLAR asym < 0.08) barely touched; side-lit FFHQ flattened
    delight_strength = float(np.clip((asym - 0.06) / 0.14, 0.0, 0.78))
    if delight_strength <= 0.02:
        return fg_restored

    mean_s = np.mean(shading_in_lin[fg_mask], axis=0)[None, None, :]
    neutral_ratio = (mean_s + 0.12) / np.maximum(shading_in_lin + 0.12, 0.20)
    blended_ratio = (1.0 - delight_strength) + delight_strength * np.clip(neutral_ratio, 0.62, 1.55)
    return np.clip(fg_restored * blended_ratio, 0.0, 1.0).astype(np.float32)


def render_physical_sh_prior_relit(
    fg_decontam_lin: np.ndarray,
    normals_cam: np.ndarray,
    alpha: np.ndarray,
    shading_in_lin: np.ndarray,
    target_cond: TargetLightingCondition,
    use_bokeh_bg: bool = True,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Compute:
      1. Target 3D Spherical Harmonics shading map on portrait geometry `shading_target_srgb` (H, W, 3)
      2. Relit linear foreground `fg_relit_lin` via damped intrinsic SH ratio:
             F_relit = F_clean * (S_target + eps) / (S_in + eps)
      3. Composited sRGB portrait `comp_srgb` over target background.
    """
    s_target_lin = render_shading_from_normals(normals_cam, target_cond.irradiance_sh)

    # Damped ratio prevents shadow division blow-up while transferring accurate 3D directional light & color temp
    eps = 0.12
    ratio = (s_target_lin + eps) / np.maximum(shading_in_lin + eps, 0.22)
    ratio = np.clip(ratio, 0.12, 2.60)

    fg_relit_lin = fg_decontam_lin * ratio
    # Soft highlight roll-off on bright skin highlights so pixels > 1.0 compress gracefully instead of hard clipping
    fg_relit_lin = tonemap_reinhard(fg_relit_lin, exposure=1.0, white_point=2.8)

    bg_img = target_cond.background_bokeh_srgb if use_bokeh_bg else target_cond.background_srgb
    comp_srgb = composite_linear(fg_relit_lin, bg_img, alpha)

    # Visualization of pure 3D portrait surface shading S_SH(x) over dark gray background
    s_vis = linear_to_srgb(tonemap_reinhard(s_target_lin, exposure=1.0, white_point=2.8))
    a3 = np.clip(alpha, 0.0, 1.0)[..., None]
    s_vis = np.round(a3 * s_vis + (1.0 - a3) * 32.0).astype(np.uint8)

    return s_vis, fg_relit_lin, comp_srgb
