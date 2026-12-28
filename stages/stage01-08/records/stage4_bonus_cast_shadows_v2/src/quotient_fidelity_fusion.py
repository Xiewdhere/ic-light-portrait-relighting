"""
Module 4: Cross-Guided Linear Radiance Dichromatic Quotient Fidelity Fusion
DIP 2026 Final Project (Question 2: Portrait Relighting)

Solves the core flaw of latent diffusion relighting (VAE + UNet facial identity drift,
skin pore smoothing, eye/mouth contour alteration, and clothing weave distortion):

  1. Exact O(1) Cross-Guided Image Filter (He, Sun & Tang, TPAMI 2013):
     Uses the ORIGINAL portrait's clean linear luminance G(x) as the structural guide
     for BOTH the input foreground F_clean(x) and the diffusion-relit foreground I_gen(x):
         B_in  = GF_G(F_clean; r_base, eps)
         B_gen = GF_G(I_gen;   r_base, eps)
     Because G(x) comes strictly from the original portrait, any 1-3 pixel anatomical shift
     hallucinated by the UNet is snapped back to the true anatomical boundaries without halo!

  2. Linear-Radiance Dichromatic Reflection Fusion (Shafer 1985):
     - Multiplicative diffuse irradiance ratio transfer:
           F_diffuse(x) = F_clean(x) * ((B_gen(x) + delta) / (B_in(x) + delta))
       preserving 100% of original high-frequency skin pores, moles, eyelashes, and identity!
     - Additive silhouette rim-light & smooth skin specular sheen transfer:
       extracts positive highlight excess from a fine-scale cross-guided layer and adds it
       selectively along hair/shoulder rim boundaries and smooth non-landmark skin zones
       (strictly masked away from high-gradient dark landmarks like eyes, nostrils, and lips).
"""

from __future__ import annotations
from dataclasses import dataclass
import cv2
import numpy as np

from foreground_matting import composite_linear
from lighting_adapter import linear_to_srgb, srgb_to_linear, tonemap_reinhard


@dataclass
class QuotientFusionOutput:
    relit_fg_lin: np.ndarray        # (H, W, 3) float32 linear relit foreground
    composited_srgb: np.ndarray     # (H, W, 3) uint8 final portrait over target background
    ratio_vis_srgb: np.ndarray      # (H, W, 3) uint8 visualization of smooth RGB relighting ratio
    rim_spec_vis_srgb: np.ndarray   # (H, W, 3) uint8 visualization of additive rim/specular component


def cross_guided_filter(
    guide_gray: np.ndarray,
    src_rgb: np.ndarray,
    radius: int,
    eps: float = 2e-3,
) -> np.ndarray:
    """
    Exact O(1) Guided Image Filter with scalar 1-channel guide `guide_gray` (H, W)
    applied independently to each channel of `src_rgb` (H, W, 3) in float32.
    """
    ksize = (2 * radius + 1, 2 * radius + 1)
    g = guide_gray.astype(np.float32)
    p = src_rgb.astype(np.float32)

    mean_g = cv2.boxFilter(g, ddepth=-1, ksize=ksize, borderType=cv2.BORDER_REFLECT)
    mean_gg = cv2.boxFilter(g * g, ddepth=-1, ksize=ksize, borderType=cv2.BORDER_REFLECT)
    var_g = np.maximum(mean_gg - mean_g * mean_g, 0.0)

    mean_p = cv2.boxFilter(p, ddepth=-1, ksize=ksize, borderType=cv2.BORDER_REFLECT)
    mean_gp = cv2.boxFilter(g[..., None] * p, ddepth=-1, ksize=ksize, borderType=cv2.BORDER_REFLECT)
    cov_gp = mean_gp - mean_g[..., None] * mean_p

    a = cov_gp / (var_g[..., None] + eps)
    b = mean_p - a * mean_g[..., None]

    mean_a = cv2.boxFilter(a, ddepth=-1, ksize=ksize, borderType=cv2.BORDER_REFLECT)
    mean_b = cv2.boxFilter(b, ddepth=-1, ksize=ksize, borderType=cv2.BORDER_REFLECT)
    q = mean_a * g[..., None] + mean_b
    return np.maximum(q, 0.0)


def fuse_relighting_quotient_dichromatic(
    fg_clean_lin: np.ndarray,
    gen_relit_srgb: np.ndarray,
    alpha: np.ndarray,
    target_bg_srgb: np.ndarray,
    phys_ref_srgb: np.ndarray | None = None,
    normals_cam: np.ndarray | None = None,
    dominant_dir: np.ndarray | None = None,
    base_radius_frac: float = 0.052,
    guide_eps: float = 2.2e-2,
    ratio_damping: float = 0.008,
    rim_weight: float = 0.72,
    spec_weight: float = 0.30,
    blinn_sheen_weight: float = 0.10,
) -> QuotientFusionOutput:
    """
    Fuse directional/color relighting + rim/specular highlights from `gen_relit_srgb`
    onto the 100%-authentic high-resolution linear foreground `fg_clean_lin`.
    Enhancements in Polish v2:
      - Two-band (macro + anatomical mid-scale) Cross-Guided Ratio preserves sharper nose/cheek
        shading contrast on smooth skin while strictly protecting eyes/brows/lips with macro smoothing.
      - Lit-cheek physical exposure anchor prevents diffusion skin-tone tanning drift.
      - Optional 3D-normal Blinn-Phong micro-sheen restores lively photographic skin highlights.
    """
    h, w, _ = fg_clean_lin.shape
    if gen_relit_srgb.shape[:2] != (h, w):
        gen_relit_srgb = cv2.resize(gen_relit_srgb, (w, h), interpolation=cv2.INTER_LANCZOS4)

    gen_lin = srgb_to_linear(gen_relit_srgb)
    a = np.clip(alpha.astype(np.float32), 0.0, 1.0)

    # Structural guide G(x): clean original linear luminance
    guide_lum = (
        0.2126 * fg_clean_lin[..., 0]
        + 0.7152 * fg_clean_lin[..., 1]
        + 0.0722 * fg_clean_lin[..., 2]
    ).astype(np.float32)

    # Lit-cheek physical exposure anchor: prevent diffusion model from giving fair skin a dark tan
    if phys_ref_srgb is not None:
        if phys_ref_srgb.shape[:2] != (h, w):
            phys_ref_srgb = cv2.resize(phys_ref_srgb, (w, h), interpolation=cv2.INTER_LINEAR)
        phys_lin = srgb_to_linear(phys_ref_srgb)
        fg_mid = (a > 0.85) & (guide_lum > 0.12) & (guide_lum < 0.88)
        if int(np.sum(fg_mid)) > 200:
            gen_lum = 0.2126 * gen_lin[..., 0] + 0.7152 * gen_lin[..., 1] + 0.0722 * gen_lin[..., 2]
            phys_lum = 0.2126 * phys_lin[..., 0] + 0.7152 * phys_lin[..., 1] + 0.0722 * phys_lin[..., 2]
            p75_gen = float(np.percentile(gen_lum[fg_mid], 75))
            p75_phys = float(np.percentile(phys_lum[fg_mid], 75))
            raw_gain = p75_phys / max(p75_gen, 1e-3)
            anchored_gain = float(np.clip(raw_gain, 0.75, 1.85))
            gen_lin = gen_lin * (0.68 * anchored_gain + 0.32)

    # Mid-tone diffuse confidence weighting: prevents dark pupils/brows/hair (guide_lum < 0.08)
    # from dominating local ratio denominator when UNet alters iris color or eyebrow thickness!
    w_mid = np.clip((guide_lum - 0.08) / 0.18, 0.02, 1.0) * np.clip((a - 0.10) / 0.40, 0.02, 1.0)
    sig_illum = max(12.0, 0.030 * min(h, w))
    ks_illum = int(2 * round(2.5 * sig_illum) + 1)
    w_den = cv2.GaussianBlur(w_mid, (ks_illum, ks_illum), sigmaX=sig_illum, sigmaY=sig_illum)[..., None] + 1e-4
    pre_in = cv2.GaussianBlur(fg_clean_lin * w_mid[..., None], (ks_illum, ks_illum), sigmaX=sig_illum, sigmaY=sig_illum) / w_den
    pre_gen = cv2.GaussianBlur(gen_lin * w_mid[..., None], (ks_illum, ks_illum), sigmaX=sig_illum, sigmaY=sig_illum) / w_den

    r_base = max(26, int(round(base_radius_frac * min(h, w))))
    r_mid = max(10, int(round(0.017 * min(h, w))))
    r_fine = max(4, int(round(0.006 * min(h, w))))

    base_in = cross_guided_filter(guide_lum, pre_in, radius=r_base, eps=guide_eps)
    base_gen = cross_guided_filter(guide_lum, pre_gen, radius=r_base, eps=guide_eps)
    ratio_macro = (base_gen + ratio_damping) / np.maximum(base_in + ratio_damping, 0.06)

    # Medium-scale shading band for sharper nose/cheek shadow transitions on smooth skin zones
    sig_mid = max(5.0, 0.011 * min(h, w))
    ks_mid = int(2 * round(2.5 * sig_mid) + 1)
    w_den_m = cv2.GaussianBlur(w_mid, (ks_mid, ks_mid), sigmaX=sig_mid, sigmaY=sig_mid)[..., None] + 1e-4
    pre_in_m = cv2.GaussianBlur(fg_clean_lin * w_mid[..., None], (ks_mid, ks_mid), sigmaX=sig_mid, sigmaY=sig_mid) / w_den_m
    pre_gen_m = cv2.GaussianBlur(gen_lin * w_mid[..., None], (ks_mid, ks_mid), sigmaX=sig_mid, sigmaY=sig_mid) / w_den_m
    mid_in = cross_guided_filter(guide_lum, pre_in_m, radius=r_mid, eps=1.2e-2)
    mid_gen = cross_guided_filter(guide_lum, pre_gen_m, radius=r_mid, eps=1.2e-2)
    ratio_mid = (mid_gen + 0.018) / np.maximum(mid_in + 0.018, 0.08)

    gx = cv2.Sobel(guide_lum, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(guide_lum, cv2.CV_32F, 0, 1, ksize=3)
    grad_mag = np.sqrt(gx * gx + gy * gy)
    smooth_skin_gate = (
        np.exp(-np.square(grad_mag / 0.13))
        * np.clip((guide_lum - 0.14) / 0.14, 0.0, 1.0)
        * np.clip((a - 0.60) / 0.30, 0.0, 1.0)
    )[..., None]

    ratio = (1.0 - 0.42 * smooth_skin_gate) * ratio_macro + (0.42 * smooth_skin_gate) * ratio_mid
    ratio = np.clip(ratio, 0.02, 3.20)
    fg_diffuse = fg_clean_lin * ratio

    # Additive rim light & smooth skin specular sheen (Shafer Dichromatic Model)
    fine_gen = cross_guided_filter(guide_lum, gen_lin, radius=r_fine, eps=8e-3)
    base_gen_local = cross_guided_filter(guide_lum, gen_lin, radius=max(12, r_base // 2), eps=1.5e-2)
    hl_excess = np.maximum(fine_gen - base_gen_local, 0.0)

    # 1) Rim gate: within ~16 px inward of portrait silhouette boundary
    fg_bin = (a > 0.15).astype(np.uint8)
    dist_in = cv2.distanceTransform(fg_bin, cv2.DIST_L2, 5)
    sigma_rim = max(8.0, 0.018 * min(h, w))
    w_rim = np.exp(-0.5 * np.square(np.minimum(dist_in / sigma_rim, 10.0))) * (a > 0.03).astype(np.float32)

    # 2) Interior smooth specular sheen gate: suppress near high-gradient dark landmarks (eyes/brows/lips)
    smooth_zone = np.exp(-np.square(grad_mag / 0.12))
    not_dark_feature = np.clip((guide_lum - 0.10) / 0.15, 0.0, 1.0)
    w_spec = smooth_zone * not_dark_feature * (1.0 - w_rim)

    additive_hl = (rim_weight * w_rim[..., None] + spec_weight * w_spec[..., None]) * hl_excess

    # 3) Physically-aligned 3D-normal Blinn-Phong micro-sheen on illuminated facial skin
    if normals_cam is not None and dominant_dir is not None and blinn_sheen_weight > 0.0:
        l_vec = np.asarray(dominant_dir, dtype=np.float32)
        l_vec = l_vec / max(float(np.linalg.norm(l_vec)), 1e-6)
        v_vec = np.array([0.0, 0.0, 1.0], dtype=np.float32)
        h_vec = l_vec + v_vec
        h_vec = h_vec / max(float(np.linalg.norm(h_vec)), 1e-6)

        n_dot_l = np.clip(np.sum(normals_cam * l_vec[None, None, :], axis=-1), 0.0, 1.0)
        n_dot_h = np.clip(np.sum(normals_cam * h_vec[None, None, :], axis=-1), 0.0, 1.0)
        warm_skin = (
            (fg_clean_lin[..., 0] > 1.03 * fg_clean_lin[..., 1])
            & (guide_lum > 0.14)
            & (a > 0.85)
            & (np.arange(h)[:, None] < int(round(0.76 * h)))
        ).astype(np.float32)
        warm_skin = cv2.GaussianBlur(warm_skin, (9, 9), sigmaX=2.0, sigmaY=2.0)
        blinn = blinn_sheen_weight * np.power(n_dot_h, 22.0) * n_dot_l * warm_skin * smooth_zone
        # Tint sheen slightly by local target light chromaticity
        light_tint = base_gen / np.maximum(np.mean(base_gen, axis=-1, keepdims=True), 1e-3)
        light_tint = np.clip(light_tint, 0.75, 1.35)
        additive_hl = additive_hl + blinn[..., None] * light_tint
    fg_fused_lin = fg_diffuse + additive_hl
    # Graceful highlight compression above 1.0 (e.g. bright rim light / forehead sheen)
    fg_fused_lin = tonemap_reinhard(fg_fused_lin, exposure=1.0, white_point=3.2)

    comp_srgb = composite_linear(fg_fused_lin, target_bg_srgb, a)

    # Diagnostic visualizations for report ablation figures
    ratio_vis = linear_to_srgb(np.clip(ratio * 0.38, 0.0, 1.0)) * (a[..., None] > 0.05)
    rim_vis = linear_to_srgb(np.clip(additive_hl * 3.0, 0.0, 1.0))

    return QuotientFusionOutput(
        relit_fg_lin=fg_fused_lin,
        composited_srgb=comp_srgb,
        ratio_vis_srgb=ratio_vis.astype(np.uint8),
        rim_spec_vis_srgb=rim_vis.astype(np.uint8),
    )
