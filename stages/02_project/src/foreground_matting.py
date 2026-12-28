"""
Module 1: Hair-Level Soft Alpha Matting & Regularized Linear-Domain Color Decontamination
DIP 2026 Final Project (Question 2: Portrait Relighting)

Key components:
  1. PortraitMattingExtractor:
     Loads local pre-trained `BiRefNet-portrait` (or `RMBG-1.4` baseline) in float32
     on NVIDIA TITAN Xp (Pascal sm_61) completely offline, extracting continuous
     hair-strand soft alpha mattes alpha(x) in [0, 1].
  2. Closed-Form Tikhonov-Regularized Foreground Color Decontamination:
     Eliminates old-background color bleeding (e.g., bright white studio halo around
     dark hair strands in CFD/FFHQ) by solving a multi-scale normalized pull-push
     background/foreground estimation coupled with regularized linear radiance unmixing:
         min_F || alpha * F + (1 - alpha) * B_old - I ||_2^2 + lambda(alpha) || F - F_anchor ||_2^2
"""

from __future__ import annotations
from dataclasses import dataclass
from typing import Literal, Optional, Tuple
import os
import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from transformers import AutoModelForImageSegmentation

from lighting_adapter import linear_to_srgb, srgb_to_linear


@dataclass
class DecontaminationResult:
    alpha: np.ndarray                 # (H, W) float32 in [0, 1]
    fg_decontaminated_lin: np.ndarray # (H, W, 3) float32 linear RGB in [0, 1]
    fg_decontaminated_srgb: np.ndarray  # (H, W, 3) uint8 sRGB
    est_old_bg_srgb: np.ndarray       # (H, W, 3) uint8 estimated old background field
    halo_energy_reduction_pct: float  # % reduction of old-BG contamination in transition band


class PortraitMattingExtractor:
    """Offline wrapper for BiRefNet-portrait and RMBG-1.4 soft portrait matting."""

    def __init__(
        self,
        weights_root: str = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'weights'),
        backend: Literal["birefnet", "rmbg14"] = "birefnet",
        device: str = "cuda",
    ) -> None:
        self.backend = backend
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        subdir = "BiRefNet-portrait" if backend == "birefnet" else "RMBG-1.4"
        model_dir = os.path.join(weights_root, subdir)
        if not os.path.isdir(model_dir):
            raise FileNotFoundError(f"Local matting weight directory not found: {model_dir}")

        # Pascal TITAN Xp (sm_61) runs fastest & cleanest in float32 without FP16 overflow
        self.model = AutoModelForImageSegmentation.from_pretrained(
            model_dir,
            trust_remote_code=True,
            local_files_only=True,
        ).to(self.device).float().eval()

        self.infer_size = 1024
        self.mean = torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32, device=self.device).view(1, 3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32, device=self.device).view(1, 3, 1, 1)

    @torch.no_grad()
    def extract_alpha(self, rgb_uint8: np.ndarray) -> np.ndarray:
        """Predict continuous soft alpha matte (H, W) float32 in [0, 1]."""
        h, w, _ = rgb_uint8.shape
        resized = cv2.resize(rgb_uint8, (self.infer_size, self.infer_size), interpolation=cv2.INTER_LINEAR)
        x = torch.from_numpy(resized).to(self.device, dtype=torch.float32).permute(2, 0, 1).unsqueeze(0) / 255.0

        if self.backend == "birefnet":
            x_norm = (x - self.mean) / self.std
            preds = self.model(x_norm)
            logit = preds[-1] if isinstance(preds, (list, tuple)) else preds
            alpha_1024 = torch.sigmoid(logit)
        else:
            # RMBG-1.4 normalizes by [0.5, 0.5, 0.5] / [1.0, 1.0, 1.0]
            x_norm = x - 0.5
            preds = self.model(x_norm)
            raw = preds[0][0] if isinstance(preds, (list, tuple)) else preds
            ma, mi = raw.max(), raw.min()
            alpha_1024 = (raw - mi) / torch.clamp(ma - mi, min=1e-6)

        alpha_hw = F.interpolate(alpha_1024, size=(h, w), mode="bilinear", align_corners=False)
        alpha_np = alpha_hw.squeeze().detach().cpu().numpy().astype(np.float32)
        return np.clip(alpha_np, 0.0, 1.0)


def _multiscale_normalized_propagate(
    img_lin: np.ndarray,
    conf_weight: np.ndarray,
    sigmas: Tuple[float, ...] = (3.0, 13.0, 43.0),
) -> np.ndarray:
    """
    Propagate confident color samples (`conf_weight` in [0, 1]) smoothly into zero-confidence
    transition bands via coarse-to-fine normalized Gaussian convolution.
    """
    w = conf_weight.astype(np.float32)
    weighted_img = img_lin * w[..., None]

    # Start from global weighted average fallback so zero-division never happens
    w_sum_total = float(np.sum(w))
    if w_sum_total > 1e-3:
        fallback = (np.sum(weighted_img, axis=(0, 1)) / w_sum_total).astype(np.float32)
    else:
        fallback = np.median(img_lin.reshape(-1, 3), axis=0).astype(np.float32)

    acc = np.broadcast_to(fallback, img_lin.shape).copy()
    # Coarse-to-fine blend: finer scales override coarser scales wherever local support > 0
    for sigma in reversed(sigmas):
        ksize = int(2 * round(3.0 * sigma) + 1)
        num = cv2.GaussianBlur(weighted_img, (ksize, ksize), sigmaX=sigma, sigmaY=sigma)
        den = cv2.GaussianBlur(w, (ksize, ksize), sigmaX=sigma, sigmaY=sigma)[..., None]
        valid = np.clip(den / 0.02, 0.0, 1.0)
        est = num / np.maximum(den, 1e-5)
        acc = valid * est + (1.0 - valid) * acc
    return np.clip(acc, 0.0, 1.0)


def suppress_exterior_light_bulbs(rgb_uint8: np.ndarray, alpha: np.ndarray) -> np.ndarray:
    """
    Remove isolated saturated neutral-white studio LED lamp bulbs sticking out of the
    portrait silhouette in darkroom captures (e.g., POLAR Light-Stage background bulbs
    adjacent to the ear/head), without affecting normal studio/outdoor portraits, warm
    ear/face skin, eyes, or bottom clothing collars.
    """
    h, w, _ = rgb_uint8.shape
    a = np.clip(alpha.astype(np.float32), 0.0, 1.0)
    ext_mask = a < 0.05
    if int(np.sum(ext_mask)) < 200:
        return a

    rgb_f = rgb_uint8.astype(np.float32)
    lum_u8 = 0.2126 * rgb_f[..., 0] + 0.7152 * rgb_f[..., 1] + 0.0722 * rgb_f[..., 2]
    # Gate strictly to darkroom captures (median exterior brightness < 35 out of 255)
    if float(np.median(lum_u8[ext_mask])) >= 35.0:
        return a

    max_c = np.max(rgb_f, axis=-1)
    min_c = np.min(rgb_f, axis=-1)
    chroma = max_c - min_c

    # Distance from dark exterior (alpha < 0.18 or very dark pixels adjacent to exterior)
    fg_bin = (a >= 0.18).astype(np.uint8)
    dist_from_ext = cv2.distanceTransform(fg_bin, cv2.DIST_L2, 5)

    # Candidate neutral-white lamp body + bloom (restricted to upper 78% to protect white collars)
    y_grid = np.arange(h)[:, None]
    upper_zone = y_grid < int(round(0.78 * h))
    neutral_bright = (min_c > 135.0) & (chroma < 34.0) & upper_zone & (dist_from_ext < 48.0)
    bulb_core = (min_c > 225.0) & (chroma < 22.0) & upper_zone & (dist_from_ext < 36.0)

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(neutral_bright.astype(np.uint8), connectivity=8)
    bulb_mask = np.zeros((h, w), dtype=np.uint8)
    max_bulb_area = int(round(0.015 * h * w))

    for lbl in range(1, num_labels):
        area = int(stats[lbl, cv2.CC_STAT_AREA])
        if area < 8 or area > max_bulb_area:
            continue
        comp = labels == lbl
        if int(np.sum(bulb_core & comp)) < 6:
            continue
        # Must touch or sit right next to the outer silhouette boundary (dist_from_ext < 5)
        if float(np.min(dist_from_ext[comp])) > 5.0:
            continue
        bulb_mask[comp] = 1

    if not np.any(bulb_mask):
        return a

    # Dilate slightly into neutral-gray bloom halo, strictly excluding warm skin (R - B > 32)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    dilated = cv2.dilate(bulb_mask, kernel, iterations=1) > 0
    not_warm_skin = (rgb_f[..., 0] - rgb_f[..., 2]) < 32.0
    remove_zone = (dilated & not_warm_skin & upper_zone).astype(np.float32)
    remove_soft = cv2.GaussianBlur(remove_zone, (7, 7), sigmaX=1.6, sigmaY=1.6)
    return np.clip(a * (1.0 - np.clip(remove_soft * 1.35, 0.0, 1.0)), 0.0, 1.0)


def decontaminate_foreground(
    rgb_uint8: np.ndarray,
    alpha: np.ndarray,
    lambda0: float = 0.08,
) -> DecontaminationResult:
    """
    Perform closed-form Tikhonov-regularized linear color unmixing along semi-transparent
    hair/shoulder edges to remove old background color bleeding, with darkroom lamp-bulb
    stripping and optical-alpha refinement against blown-out bright backgrounds.
    """
    img_lin = srgb_to_linear(rgb_uint8)
    a = suppress_exterior_light_bulbs(rgb_uint8, alpha)

    # Check if image actually contains visible background pixels
    bg_conf = np.square(np.clip((0.08 - a) / 0.08, 0.0, 1.0))
    fg_conf = np.square(np.clip((a - 0.88) / 0.12, 0.0, 1.0))

    if float(np.mean(a < 0.08)) < 0.005:
        # Full-bleed portrait without background: keep original linear RGB
        return DecontaminationResult(
            alpha=a,
            fg_decontaminated_lin=img_lin,
            fg_decontaminated_srgb=rgb_uint8.copy(),
            est_old_bg_srgb=np.zeros_like(rgb_uint8),
            halo_energy_reduction_pct=0.0,
        )

    b_old = _multiscale_normalized_propagate(img_lin, bg_conf, sigmas=(5.0, 19.0, 61.0))
    f_anchor = _multiscale_normalized_propagate(img_lin, fg_conf, sigmas=(3.0, 11.0, 37.0))

    lum_weights = np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)
    lum_img = np.sum(img_lin * lum_weights, axis=-1)
    lum_bg = np.sum(b_old * lum_weights, axis=-1)
    lum_anchor = np.sum(f_anchor * lum_weights, axis=-1)

    # Optical-alpha refinement on wispy hair strands & inter-strand gaps over bright backgrounds:
    # When lens bloom or narrow bright gaps between dark hair locks inflate BiRefNet's alpha
    # (even up to alpha ~ 0.95), tighten alpha directly to the physical optical attenuation ratio.
    bg_excess = lum_bg - lum_anchor
    alpha_opt = np.clip((lum_bg - lum_img) / np.maximum(bg_excess, 0.08), 0.0, 1.0)
    bright_fringe_gate = (
        np.clip((bg_excess - 0.20) / 0.22, 0.0, 1.0)
        * np.clip((0.96 - a) / 0.25, 0.0, 1.0)
        * (a > 0.005).astype(np.float32)
    )
    a_refined = (1.0 - 0.92 * bright_fringe_gate) * a + (0.92 * bright_fringe_gate) * np.minimum(a, 1.04 * alpha_opt)
    # Subtle 1.2-px outer-fringe feathering while keeping solid interior untouched
    a_blur = cv2.GaussianBlur(a_refined, (5, 5), sigmaX=1.1, sigmaY=1.1)
    outer_band = np.clip((0.65 - a_refined) / 0.45, 0.0, 1.0)
    a = np.clip((1.0 - 0.5 * outer_band) * a_refined + 0.5 * outer_band * a_blur, 0.0, 1.0).astype(np.float32)

    # Closed-form solution of:
    #   min_F || a*F + (1-a)*B_old - I ||^2 + lam(a) * || F - F_anchor ||^2
    a3 = a[..., None]
    lam = (lambda0 * np.square(1.0 - a3)) + 1e-4
    unmixed_num = a3 * (img_lin - (1.0 - a3) * b_old) + lam * f_anchor
    unmixed_den = np.square(a3) + lam
    f_rgb = np.clip(unmixed_num / unmixed_den, 0.0, 1.0).astype(np.float32)

    # Physical upper-bound & strict chromaticity lock across the entire bright-background fringe:
    # Subtracting cool-white sky B_old can clip G & B to 0 while leaving R > 0 (causing neon rusty-red
    # hair streaks even at alpha ~ 0.85). Whenever old background is brighter than hair anchor,
    # lock chromaticity strictly to f_anchor across all alpha < 0.98!
    lum_unmixed = np.sum(f_rgb * lum_weights, axis=-1, keepdims=True)
    lum_anchor_3 = lum_anchor[..., None]
    bright_bg_mask = ((lum_bg > lum_anchor + 0.08) & (a < 0.98))[..., None]
    lum_unmixed = np.where(bright_bg_mask, np.minimum(lum_unmixed, 1.03 * lum_anchor_3 + 0.005), lum_unmixed)

    f_chroma_locked = np.clip(f_anchor * (lum_unmixed / np.maximum(lum_anchor_3, 1e-4)), 0.0, 1.0)
    rgb_trust = np.clip((a3 - 0.35) / 0.45, 0.0, 1.0) * (~bright_bg_mask).astype(np.float32)
    f_hat = (rgb_trust * f_rgb + (1.0 - rgb_trust) * f_chroma_locked).astype(np.float32)

    # Strict identity preservation in solid interior (a >= 0.985)
    interior = (a >= 0.985)[..., None]
    f_hat = np.where(interior, img_lin, f_hat)

    # Quantify reduction of residual old-background bleed on semi-transparent boundary (0.1 < a < 0.9)
    band = (a > 0.10) & (a < 0.90)
    if np.any(band):
        # Naive composite leaves a*(1-a)*B_old excess when placed over black background (B_new = 0),
        # whereas true premultiplied foreground should be a*F_anchor.
        naive_premult_err = float(np.mean(np.linalg.norm((img_lin - f_anchor)[band] * a[band, None], axis=-1)))
        clean_premult_err = float(np.mean(np.linalg.norm((f_hat - f_anchor)[band] * a[band, None], axis=-1)))
        reduction = 100.0 * max(0.0, naive_premult_err - clean_premult_err) / max(naive_premult_err, 1e-6)
    else:
        reduction = 0.0

    return DecontaminationResult(
        alpha=a,
        fg_decontaminated_lin=f_hat,
        fg_decontaminated_srgb=linear_to_srgb(f_hat),
        est_old_bg_srgb=linear_to_srgb(b_old),
        halo_energy_reduction_pct=round(reduction, 2),
    )


def composite_linear(
    fg_lin: np.ndarray,
    bg_srgb: np.ndarray,
    alpha: np.ndarray,
) -> np.ndarray:
    """Alpha-composite linear foreground `fg_lin` over sRGB background `bg_srgb` in linear light."""
    h, w, _ = fg_lin.shape
    if bg_srgb.shape[:2] != (h, w):
        bg_srgb = cv2.resize(bg_srgb, (w, h), interpolation=cv2.INTER_LINEAR)
    bg_lin = srgb_to_linear(bg_srgb)
    a3 = np.clip(alpha, 0.0, 1.0)[..., None]
    comp_lin = a3 * fg_lin + (1.0 - a3) * bg_lin
    return linear_to_srgb(comp_lin)
