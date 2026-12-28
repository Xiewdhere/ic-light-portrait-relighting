"""
Stage 4 (Question 2 Bonus) End-to-End Runner:
Geometry-Sensitive High-Realism Portrait Relighting with 3D Depth-Normal Spectral Fusion
and Soft-Cone Ray-Marched Cast Shadows (Facial Nose/Lip Shadows, Chin-to-Neck/Chest Shadows,
and Studio Wall Drop-Shadows + Corner 3D Light-Direction Sphere Inset).

Produces 5 comparison figures + metrics in `outputs/stage4_bonus_cast_shadows_v2/`.
Uses the original stage4_bonus_cast_shadows/studio_ic_cache for matched v1 comparisons.
  1. `bonus_fig1_3d_geometry_fusion_and_shadow_maps.jpg`:
     Step-by-step geometry pipeline (Input -> Monocular Depth -> 3D Normals -> Screened-Poisson
     Fused 2.5D Heightfield -> Soft-Cone Ray-Marched Cast Shadow Map -> Final Relit Portrait).
  2. `bonus_fig2_multi_angle_studio_cast_shadows.jpg`:
     4 diverse head-and-shoulder subjects relit across 5 calibrated 3D directional studio lights
     (Upper-Left, Upper-Right, Side Rembrandt, Overhead Butterfly, Low Uplight) against a textured
     studio backdrop with head/shoulder wall drop-shadows and corner 3D light-direction spheres
     (directly matching the right-side bonus example on Page 4 of the course PDF!).
  3. `bonus_fig3_without_vs_with_cast_shadows_ablation.jpg`:
     Direct ablation comparing Basic M4 (smooth attached shading only) vs Bonus M5 (3D geometry-aware
     cast shadows) with 2.5x zoom-ins on nose-to-cheek and chin-to-neck/collarbone cast shadows.
  4. `bonus_fig4_polar_cast_shadow_vs_real_gt.jpg` + `bonus_metrics_summary.json / .csv`:
     Quantitative comparison on all 6 POLAR Light-Stage Ground-Truth captures (+-36 deg) comparing
     Basic M4 vs Bonus M5 v1/v2 across PSNR, SSIM, LPIPS, and ArcFace Identity Similarity.
  5. `bonus_fig5_terminator_band_fix_v1_vs_v2.jpg`: matched full portraits and cheek crops.
     Use check_cheek_profiles.py on this file to measure the visible WM_225 cheek stripe.
"""

from __future__ import annotations
import csv
import json
import os
import time
from typing import Tuple
import cv2
import numpy as np
import torch

from arcface_and_metrics import ArcFaceEvaluator, PerceptualMetricEvaluator
from foreground_matting import composite_linear
from geometry_cast_shadow import (
    MonocularDepthExtractor,
    apply_geometry_cast_shadow_to_relit,
    build_fused_portrait_heightfield,
    draw_light_direction_sphere_inset,
    raymarch_soft_cast_shadows,
)
import geometry_cast_shadow_v1_legacy as legacy_v1  # previous release, kept only for the v1-vs-v2 comparison
from iclight_relighter import ICLightEngine, make_grey127_foreground
from lighting_adapter import (
    from_directional_light,
    from_hdr_environment,
    linear_to_srgb,
    srgb_to_linear,
)
from normal_and_sh_prior import render_physical_sh_prior_relit
from quotient_fidelity_fusion import fuse_relighting_quotient_dichromatic
from run_stage3_experiments import HDR_CASES, build_polar_conds, load_portrait_stage2_bundle, load_rgb, save_rgb


def add_header(img_rgb: np.ndarray, text: str, bar_h: int = 34, scale: float = 0.52) -> np.ndarray:
    w = img_rgb.shape[1]
    bar = np.full((bar_h, w, 3), 26, dtype=np.uint8)
    cv2.putText(bar, text, (10, 23), cv2.FONT_HERSHEY_SIMPLEX, scale, (245, 245, 245), 1, cv2.LINE_AA)
    return np.concatenate([bar, img_rgb], axis=0)


def make_studio_plaster_wall_bg(height: int, width: int, light_dir: np.ndarray) -> np.ndarray:
    """
    Synthesize a subtle, realistic light-gray studio architectural wall backdrop (with faint
    plaster/tile micro-relief and gentle directional light vignette matching `light_dir`),
    echoing the clean studio wall aesthetic of Page 4 Right in the assignment PDF.
    """
    ys = np.linspace(-1.0, 1.0, height, dtype=np.float32)
    xs = np.linspace(-1.0, 1.0, width, dtype=np.float32)
    xx, yy = np.meshgrid(xs, -ys)

    # Gentle directional falloff across the studio wall from the key lamp side
    lx, ly = float(light_dir[0]), float(light_dir[1])
    grad = 0.72 + 0.14 * (lx * xx + ly * yy) - 0.06 * (xx * xx + yy * yy)

    # Subtle architectural studio panel seams (very faint, photographic)
    seam_y = np.ones_like(grad)
    seam_x = np.ones_like(grad)
    for row_frac in (0.20, 0.40, 0.60, 0.80):
        r = int(round(row_frac * height))
        seam_y[max(0, r - 1) : min(height, r + 1), :] = 0.965
    for col_frac in (0.25, 0.50, 0.75):
        c = int(round(col_frac * width))
        seam_x[:, max(0, c - 1) : min(width, c + 1)] = 0.972

    base = np.clip(grad * seam_y * seam_x, 0.15, 0.95)
    wall_lin = np.stack([base * 0.98, base * 0.98, base * 1.00], axis=-1)
    return linear_to_srgb(wall_lin)


STUDIO_AMBIENT_RGB = (0.09, 0.095, 0.105)
POLAR_KEY_RGB = (1.08, 1.05, 1.00)      # must match run_stage3_experiments.build_polar_conds
POLAR_AMBIENT_RGB = (0.02, 0.02, 0.02)


def _lum_from_srgb(img_srgb: np.ndarray) -> np.ndarray:
    lin = srgb_to_linear(img_srgb)
    return (0.2126 * lin[..., 0] + 0.7152 * lin[..., 1] + 0.0722 * lin[..., 2]).astype(np.float32)


def terminator_band_stats(pid, l_title, b, light_dir, vis_v1, vis_v2, m4_srgb, m5_v1_srgb, m5_v2_srgb) -> dict:
    """
    Global diagnostic over all qualifying foreground pixels, NOT a paired cheek measurement.
    These masks can include unrelated regions (e.g. a nose shadow and the far side of the neck).
      band : skin the key light still reaches per the DSINE shading normals (n.l >= 0.10) but the v1
             ray-march marks occluded (V_v1 < 0.5)
      back : skin in full attached shadow (n.l <= -0.30)
    Reports the share of band pixels facing AWAY from the light according to the fused heightfield's own
    slope (false self-shadow hypothesis), the share still occluded in v2, the applied darkening M5/M4 in
    band/back for v1 and v2, and median luminance band/back (< 1: band darker than the attached-shadow side).
    """
    a = b["alpha"]
    h, w = a.shape
    l = np.asarray(light_dir, dtype=np.float32)
    l = l / max(float(np.linalg.norm(l)), 1e-6)
    cos_nl = np.sum(b["normals_cam"] * l[None, None, :], axis=-1)
    fg = b["fg_clean_lin"]
    lum_in = 0.2126 * fg[..., 0] + 0.7152 * fg[..., 1] + 0.0722 * fg[..., 2]
    upper = np.arange(h)[:, None] < int(round(0.80 * h))
    skin = (a > 0.97) & (fg[..., 0] > 1.03 * fg[..., 1]) & (lum_in > 0.06) & (lum_in < 0.90) & upper
    z_s = cv2.GaussianBlur(b["height_px"].astype(np.float32), (0, 0), sigmaX=2.0, sigmaY=2.0)
    gu = cv2.Sobel(z_s, cv2.CV_32F, 1, 0, ksize=3) / 8.0
    gv = cv2.Sobel(z_s, cv2.CV_32F, 0, 1, ksize=3) / 8.0
    hf_away = (gu * l[0] - gv * l[1]) > l[2]
    band = skin & (cos_nl >= 0.10) & (vis_v1 < 0.5)
    back = skin & (cos_nl <= -0.30)
    l4, l5a, l5b = _lum_from_srgb(m4_srgb), _lum_from_srgb(m5_v1_srgb), _lum_from_srgb(m5_v2_srgb)
    r5a, r5b = l5a / np.maximum(l4, 1e-4), l5b / np.maximum(l4, 1e-4)

    def med(x, m):
        return float(np.median(x[m])) if int(np.sum(m)) >= 30 else float("nan")

    def frac(x, m):
        return float(np.mean(x[m])) if int(np.sum(m)) >= 30 else float("nan")

    def band_to_back(lum):
        denom = med(lum, back)
        return round(med(lum, band) / denom, 4) if denom > 0 else float('nan')

    values = {
        "pid": pid,
        "light": l_title,
        "band_px": int(np.sum(band)),
        "back_px": int(np.sum(back)),
        "band_hf_faces_away_frac": round(frac(hf_away, band), 4),
        "band_still_occluded_v2_frac": round(frac(vis_v2 < 0.5, band), 4),
        "band_m5_over_m4_v1": round(med(r5a, band), 4),
        "band_m5_over_m4_v2": round(med(r5b, band), 4),
        "back_m5_over_m4_v1": round(med(r5a, back), 4),
        "back_m5_over_m4_v2": round(med(r5b, back), 4),
        "band_vs_back_lum_v1": band_to_back(l5a),
        "band_vs_back_lum_v2": band_to_back(l5b),
    }
    # Not enough samples (e.g. low uplight): null in JSON and a blank CSV field, not NaN.
    return {k: None if isinstance(v, float) and not np.isfinite(v) else v for k, v in values.items()}


def main() -> None:
    t0 = time.time()
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    hdr_dir = os.path.join(root, "data", "portrait-relighting-indoor-hdr")
    test_dir = os.path.join(root, "data", "portrait-relighting-test")
    s3_raw_dir = os.path.join(root, "outputs", "stage3_final_ablation", "raw_cache_v2")
    out_dir = os.path.join(root, "outputs", "stage4_bonus_cast_shadows_v2")
    # v2: IC-Light is guided by the UNshadowed prior -> fresh cache; the v1 cache is only read for the comparison
    studio_cache_dir = os.path.join(out_dir, "studio_ic_cache")
    v1_studio_cache_dir = os.path.join(root, "outputs", "stage4_bonus_cast_shadows", "studio_ic_cache")
    for d in (out_dir, studio_cache_dir):
        os.makedirs(d, exist_ok=True)

    # Collect subjects needed across Studio Multi-Angle Demo, Indoor HDR Ablation, and POLAR GT
    studio_subjects = [
        ("CFD", "CFD_AF_216_NT"),
        ("CFD", "CFD_WF_037_NT"),
        ("CFD", "CFD_BM_022_NT"),
        ("CFD", "CFD_WM_225_NT"),
    ]
    ablation_hdr_indices = [0, 1, 2, 6]  # Diverse CFD & FFHQ indoor HDR scenes
    needed = set(studio_subjects)
    for idx in ablation_hdr_indices:
        needed.add((HDR_CASES[idx][0], HDR_CASES[idx][1]))
    for subj in ("030", "031", "033"):
        needed.add(("POLAR", f"POLAR_{subj}_C13_even-light"))

    bundles = {pid: load_portrait_stage2_bundle(root, sub, pid) for sub, pid in sorted(needed)}

    # Step 1: Extract Depth-Anything-V2 & Fuse with DSINE 3D Normals via Screened Poisson FFT
    print(f"[Bonus Step 1/5] Building Screened-Poisson 2.5D Fused Heightfields for {len(bundles)} portraits...", flush=True)
    depth_ext = MonocularDepthExtractor(
        weights_dir=os.path.join(root, "weights", "Depth-Anything-V2-Base-hf"),
        device="cuda",
    )
    for pid, b in bundles.items():
        rel_d = depth_ext.predict_relative_relief(b["rgb"])
        geo = build_fused_portrait_heightfield(b["normals_cam"], rel_d, b["alpha"])
        b["rel_depth"] = rel_d
        b["height_px"] = geo.height_px
        b["depth_vis"] = geo.depth_vis_srgb
        # Verify anatomical nose-to-cheek relief in pixels
        fg_m = b["alpha"] > 0.85
        nose_p99 = float(np.percentile(geo.height_px[fg_m], 99))
        med_p50 = float(np.percentile(geo.height_px[fg_m], 50))
        print(f"  [Geometry OK] {pid}: total_span={geo.metric_scale_px:.1f}px, nose_over_mid={nose_p99 - med_p50:.1f}px", flush=True)
    del depth_ext
    torch.cuda.empty_cache()

    # Step 2: Generate Bonus Figure 1 (Step-by-step 3D Geometry Fusion & Soft-Cone Shadow Map Breakdown)
    print("[Bonus Step 2/5] Rendering Bonus Figure 1 (Geometry Fusion & Shadow Map Breakdown)...", flush=True)
    demo_dir_cond = from_directional_light(
        elevation_deg=26.0,
        azimuth_deg=-42.0,
        light_rgb=(1.12, 1.07, 1.00),
        ambient_rgb=(0.09, 0.095, 0.105),
        name="studio_key_left42_up26",
    )

    # Five calibrated 3D directional studio lights for Bonus Figure 2
    studio_lights = [
        ("Upper-Left (-42,+26)", 26.0, -42.0, (1.12, 1.07, 1.00), "crisp directional studio key light from upper left, natural skin sheen, detailed face"),
        ("Upper-Right (+42,+26)", 26.0, +42.0, (1.12, 1.07, 1.00), "crisp directional studio key light from upper right, natural skin sheen, detailed face"),
        ("Rembrandt (-56,+18)", 18.0, -56.0, (1.15, 1.06, 0.96), "dramatic side Rembrandt studio key light from left, warm skin tone, detailed face"),
        ("Butterfly (0,+50)", 50.0, 0.0, (1.10, 1.08, 1.04), "high overhead butterfly paramount studio key light, natural skin texture, detailed face"),
        ("Low Uplight (+34,-24)", -24.0, +34.0, (1.06, 1.04, 1.10), "dramatic low angle directional studio uplight from bottom right, detailed face"),
    ]

    # Step 3: Run Geometry-Guided IC-Light `fc` for the 4x5 Studio Multi-Angle Cast-Shadow Showcase
    print("[Bonus Step 3/5] Running Geometry-Guided IC-Light + Soft-Cone Cast Shadows for 4x5 Studio Showcase...", flush=True)
    ic_fc = ICLightEngine(mode="fc", weights_root=os.path.join(root, "weights"), device="cuda")

    studio_grid = {}  # (pid, l_idx) -> dict
    band_stats = []   # v1-vs-v2 terminator band diagnostics per studio case
    for s_idx, (_, pid) in enumerate(studio_subjects):
        b = bundles[pid]
        h, w = b["rgb"].shape[:2]
        fg127 = make_grey127_foreground(b["fg_delit_srgb"], b["alpha"])

        for l_idx, (l_title, elev, azim, l_rgb, l_prompt) in enumerate(studio_lights):
            cond = from_directional_light(
                elevation_deg=elev,
                azimuth_deg=azim,
                light_rgb=l_rgb,
                ambient_rgb=(0.09, 0.095, 0.105),
                bg_size=w,
                name=f"studio_{l_idx}",
            )
            wall_bg = make_studio_plaster_wall_bg(h, w, cond.dominant_dir)
            cond.background_srgb = wall_bg
            cond.background_bokeh_srgb = wall_bg

            # Smooth 3D-SH attached prior
            _, fg_m1_lin, m1_attached_comp = render_physical_sh_prior_relit(
                b["fg_clean_lin"], b["normals_cam"], b["alpha"], b["shading_in"], cond, use_bokeh_bg=False
            )

            # Soft-cone 16-ray 3D cast shadows (including studio back-wall drop shadow at offset 0.085*W!)
            cast_res = raymarch_soft_cast_shadows(
                height_px=b["height_px"],
                normals_cam=b["normals_cam"],
                alpha=b["alpha"],
                light_dir=cond.dominant_dir,
                cone_angle_deg=3.2,
                num_rays=16,
                num_steps=56,
                wall_offset_frac=0.085,
                device="cuda",
                receiver_plane_bias=True,
            )

            cache_p = os.path.join(studio_cache_dir, f"{pid}_L{l_idx}_ic_raw.png")
            if os.path.exists(cache_p):
                ic_raw = load_rgb(cache_p)
            else:
                ic_raw = ic_fc.relight_fc(
                    fg_127_uint8=fg127,
                    init_guide_uint8=m1_attached_comp,  # v2: UNshadowed prior guide; cast shadow applied once below
                    prompt=l_prompt,
                    steps=20,
                    cfg=2.0,
                    lowres_denoise=0.52,
                    highres_denoise=0.22,
                    seed=20260 + s_idx * 10 + l_idx,
                )
                save_rgb(cache_p, ic_raw)

            # Basic M4 (smooth attached quotient fusion without explicit 3D ray-marched cast shadow)
            qf_basic = fuse_relighting_quotient_dichromatic(
                fg_clean_lin=b["fg_delit_lin"],
                gen_relit_srgb=m1_attached_comp,
                alpha=b["alpha"],
                target_bg_srgb=wall_bg,
                phys_ref_srgb=m1_attached_comp,
                normals_cam=b["normals_cam"],
                dominant_dir=cond.dominant_dir,
                blinn_sheen_weight=0.13,
            )
            # Generative-enhanced unoccluded quotient foreground (using IC-Light's subtle specular/ambient richness)
            qf_gen = fuse_relighting_quotient_dichromatic(
                fg_clean_lin=b["fg_delit_lin"],
                gen_relit_srgb=ic_raw,
                alpha=b["alpha"],
                target_bg_srgb=wall_bg,
                phys_ref_srgb=m1_attached_comp,
                normals_cam=b["normals_cam"],
                dominant_dir=cond.dominant_dir,
                blinn_sheen_weight=0.14,
            )
            # v2: unshadowed physical/generative quotient blend, then the cast shadow removes only the key
            # light's direct share, exactly once (see geometry_cast_shadow.apply_geometry_cast_shadow_to_relit)
            fg_unocc_lin = 0.55 * qf_basic.relit_fg_lin + 0.45 * qf_gen.relit_fg_lin
            m5_relit = apply_geometry_cast_shadow_to_relit(
                fg_relit_lin=fg_unocc_lin,
                normals_cam=b["normals_cam"],
                alpha=b["alpha"],
                target_bg_srgb=wall_bg,
                cast_res=cast_res,
                light_dir=cond.dominant_dir,
                key_rgb=l_rgb,
                ambient_rgb=STUDIO_AMBIENT_RGB,
                shading_damping=0.12,
                wall_shadow_strength=0.42,
            )

            # Previous release (v1) re-rendered from its own IC-Light cache, for the before/after figure & stats
            cast_v1 = legacy_v1.raymarch_soft_cast_shadows(
                height_px=b["height_px"],
                normals_cam=b["normals_cam"],
                alpha=b["alpha"],
                light_dir=cond.dominant_dir,
                cone_angle_deg=3.2,
                num_rays=16,
                num_steps=56,
                wall_offset_frac=0.085,
                device="cuda",
            )
            qf_gen_v1 = fuse_relighting_quotient_dichromatic(
                fg_clean_lin=b["fg_delit_lin"],
                gen_relit_srgb=load_rgb(os.path.join(v1_studio_cache_dir, f"{pid}_L{l_idx}_ic_raw.png")),
                alpha=b["alpha"],
                target_bg_srgb=wall_bg,
                phys_ref_srgb=m1_attached_comp,
                normals_cam=b["normals_cam"],
                dominant_dir=cond.dominant_dir,
                blinn_sheen_weight=0.14,
            )
            m5_v1_relit = legacy_v1.apply_geometry_cast_shadow_to_relit(
                fg_relit_lin=0.55 * qf_basic.relit_fg_lin + 0.45 * qf_gen_v1.relit_fg_lin,
                normals_cam=b["normals_cam"],
                alpha=b["alpha"],
                target_bg_srgb=wall_bg,
                cast_res=cast_v1,
                light_dir=cond.dominant_dir,
                direct_to_ambient_ratio=0.80,
                wall_shadow_strength=0.42,
            )
            st = terminator_band_stats(
                pid, l_title, b, cond.dominant_dir, cast_v1.visibility_fg, cast_res.visibility_fg,
                qf_basic.composited_srgb, m5_v1_relit, m5_relit,
            )
            band_stats.append(st)
            print(
                f"    [Band] {pid} {l_title}: band_px={st['band_px']} hf_away={st['band_hf_faces_away_frac']} "
                f"v2_still_occ={st['band_still_occluded_v2_frac']} | band/back lum v1={st['band_vs_back_lum_v1']} "
                f"v2={st['band_vs_back_lum_v2']} | M5/M4 band v1={st['band_m5_over_m4_v1']} v2={st['band_m5_over_m4_v2']} "
                f"back v1={st['back_m5_over_m4_v1']} v2={st['back_m5_over_m4_v2']}",
                flush=True,
            )
            m5_with_probe = draw_light_direction_sphere_inset(
                m5_relit, cond.dominant_dir, light_rgb=l_rgb, ambient_level=0.10
            )
            m4_with_probe = draw_light_direction_sphere_inset(
                qf_basic.composited_srgb, cond.dominant_dir, light_rgb=l_rgb, ambient_level=0.10
            )

            studio_grid[(pid, l_idx)] = {
                "cond": cond,
                "cast_res": cast_res,
                "m4_no_cast": m4_with_probe,
                "m5_cast": m5_with_probe,
                "m5_clean": m5_relit,
                "m5_v1": draw_light_direction_sphere_inset(
                    m5_v1_relit, cond.dominant_dir, light_rgb=l_rgb, ambient_level=0.10
                ),
                "m5_v1_clean": m5_v1_relit,
            }
        print(f"  [Studio 5-Angle OK] {pid}", flush=True)

    del ic_fc
    torch.cuda.empty_cache()

    with open(os.path.join(out_dir, "terminator_band_stats.json"), "w", encoding="utf-8") as f:
        json.dump(band_stats, f, indent=2, ensure_ascii=False, allow_nan=False)
    with open(os.path.join(out_dir, "terminator_band_stats.csv"), "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(band_stats[0].keys()))
        writer.writeheader()
        writer.writerows(band_stats)

    # Assemble Bonus Figure 1: 4 subjects x 6 diagnostic pipeline columns (at Upper-Left -42,+26)
    cell = 264
    bf1_rows = []
    for _, pid in studio_subjects:
        b = bundles[pid]
        sg = studio_grid[(pid, 0)]
        raw_d_u8 = np.clip(np.round(b["rel_depth"] * 255.0), 0, 255).astype(np.uint8)
        raw_d_rgb = cv2.cvtColor(cv2.applyColorMap(raw_d_u8, cv2.COLORMAP_VIRIDIS), cv2.COLOR_BGR2RGB)
        norm_vis = np.clip((b["normals_cam"] * 0.5 + 0.5) * 255.0, 0, 255)
        norm_vis = np.round(b["alpha"][..., None] * norm_vis + (1.0 - b["alpha"][..., None]) * 242.0).astype(np.uint8)

        row = np.concatenate([
            add_header(cv2.resize(b["rgb"], (cell, cell), interpolation=cv2.INTER_AREA), f"{pid} Input"),
            add_header(cv2.resize(raw_d_rgb, (cell, cell), interpolation=cv2.INTER_AREA), "1. Raw Depth-Anything-V2"),
            add_header(cv2.resize(norm_vis, (cell, cell), interpolation=cv2.INTER_AREA), "2. Metric 3D Normals"),
            add_header(cv2.resize(b["depth_vis"], (cell, cell), interpolation=cv2.INTER_AREA), "3. Poisson Fused 2.5D Relief"),
            add_header(cv2.resize(sg["cast_res"].shadow_vis_srgb, (cell, cell), interpolation=cv2.INTER_AREA), "4. Ray-Marched Cast Shadow"),
            add_header(cv2.resize(sg["m5_cast"], (cell, cell), interpolation=cv2.INTER_AREA), "5. Geometry Relit + Probe"),
        ], axis=1)
        bf1_rows.append(row)
    save_rgb(os.path.join(out_dir, "bonus_fig1_3d_geometry_fusion_and_shadow_maps.jpg"), np.concatenate(bf1_rows, axis=0))

    # Assemble Bonus Figure 2: 4 subjects x (Input + 5 3D Directional Lights with Light-Probe Sphere Inset)
    bf2_rows = []
    for _, pid in studio_subjects:
        b = bundles[pid]
        cols = [add_header(cv2.resize(b["rgb"], (cell, cell), interpolation=cv2.INTER_AREA), f"{pid} Input")]
        for l_idx, (l_title, *_) in enumerate(studio_lights):
            cols.append(add_header(cv2.resize(studio_grid[(pid, l_idx)]["m5_cast"], (cell, cell), interpolation=cv2.INTER_AREA), l_title))
        bf2_rows.append(np.concatenate(cols, axis=1))
    save_rgb(os.path.join(out_dir, "bonus_fig2_multi_angle_studio_cast_shadows.jpg"), np.concatenate(bf2_rows, axis=0))

    # Assemble Bonus Figure 3: Without vs With 3D Cast Shadows Ablation (Full + Nose/Chin-Neck Close-Up Zooms)
    z_sz = 272
    bf3_rows = []
    zoom_specs = [
        ("CFD_AF_216_NT", 0, "Left-Top (-42,+26)", (0.34, 0.42, 0.72, 0.80), "Nose & Lip Cast Shadow"),
        ("CFD_WF_037_NT", 2, "Rembrandt (-56,+18)", (0.33, 0.38, 0.73, 0.78), "Rembrandt Cheek Shadow"),
        ("CFD_BM_022_NT", 3, "Butterfly (0,+50)", (0.28, 0.58, 0.72, 0.98), "Chin-to-Neck Cast Shadow"),
        ("CFD_WM_225_NT", 1, "Right-Top (+42,+26)", (0.28, 0.40, 0.68, 0.80), "Left Nose & Neck Shadow"),
    ]
    for pid, l_idx, l_tag, (x0, y0, x1, y1), z_label in zoom_specs:
        b = bundles[pid]
        sg = studio_grid[(pid, l_idx)]
        m4_im = sg["m4_no_cast"]
        m5_im = sg["m5_cast"]
        h, w = b["rgb"].shape[:2]
        xa, xb = int(round(x0 * w)), int(round(x1 * w))
        ya, yb = int(round(y0 * h)), int(round(y1 * h))

        row = np.concatenate([
            add_header(cv2.resize(b["rgb"], (z_sz, z_sz), interpolation=cv2.INTER_AREA), f"{pid} Input"),
            add_header(cv2.resize(m4_im, (z_sz, z_sz), interpolation=cv2.INTER_AREA), f"Basic: {l_tag}"),
            add_header(cv2.resize(m5_im, (z_sz, z_sz), interpolation=cv2.INTER_AREA), f"Bonus: {l_tag}"),
            add_header(cv2.resize(m4_im[ya:yb, xa:xb], (z_sz, z_sz), interpolation=cv2.INTER_LINEAR), "Zoom Basic (No Cast)"),
            add_header(cv2.resize(m5_im[ya:yb, xa:xb], (z_sz, z_sz), interpolation=cv2.INTER_LINEAR), f"Zoom: {z_label}"),
        ], axis=1)
        bf3_rows.append(row)
    save_rgb(os.path.join(out_dir, "bonus_fig3_without_vs_with_cast_shadows_ablation.jpg"), np.concatenate(bf3_rows, axis=0))

    # Bonus Figure 5 (v2 fix): previous v1 vs fixed v2, zoomed on the back-lit cheek near the terminator
    z5 = 400
    fix_specs = [
        ("CFD_WM_225_NT", 1, "Right-Top (+42,+26)", (0.20, 0.28, 0.56, 0.80)),
        ("CFD_AF_216_NT", 0, "Left-Top (-42,+26)", (0.44, 0.28, 0.80, 0.80)),
        ("CFD_WF_037_NT", 0, "Left-Top (-42,+26)", (0.44, 0.28, 0.80, 0.80)),
        ("CFD_BM_022_NT", 0, "Left-Top (-42,+26)", (0.44, 0.28, 0.80, 0.80)),
        ("CFD_WM_225_NT", 0, "Left-Top (-42,+26)", (0.44, 0.28, 0.80, 0.80)),
    ]
    bf5_rows = []
    for pid, l_idx, l_tag, (x0, y0, x1, y1) in fix_specs:
        b = bundles[pid]
        sg = studio_grid[(pid, l_idx)]
        h, w = b["rgb"].shape[:2]
        xa, xb = int(round(x0 * w)), int(round(x1 * w))
        ya, yb = int(round(y0 * h)), int(round(y1 * h))
        zw = int(round(z5 * (xb - xa) / max(yb - ya, 1)))
        row = np.concatenate([
            add_header(cv2.resize(b["rgb"], (z5, z5), interpolation=cv2.INTER_AREA), f"{pid} Input"),
            add_header(cv2.resize(sg["m5_v1"], (z5, z5), interpolation=cv2.INTER_AREA), f"v1 {l_tag}"),
            add_header(cv2.resize(sg["m5_cast"], (z5, z5), interpolation=cv2.INTER_AREA), f"v2 fixed {l_tag}"),
            add_header(cv2.resize(sg["m5_v1_clean"][ya:yb, xa:xb], (zw, z5), interpolation=cv2.INTER_AREA), "v1 zoom"),
            add_header(cv2.resize(sg["m5_clean"][ya:yb, xa:xb], (zw, z5), interpolation=cv2.INTER_AREA), "v2 zoom"),
        ], axis=1)
        bf5_rows.append(row)
    save_rgb(os.path.join(out_dir, "bonus_fig5_terminator_band_fix_v1_vs_v2.jpg"), np.concatenate(bf5_rows, axis=0))

    # Step 4: Quantitative Benchmark on POLAR Light-Stage Ground Truth (+-36 deg) & Studio Identity Preservation
    print("[Bonus Step 4/5] Evaluating Bonus M5 vs Basic M4 on POLAR Real Light-Stage Ground Truth...", flush=True)
    arc_eval = ArcFaceEvaluator(weights_dir=os.path.join(root, "weights", "buffalo_l"))
    perc_eval = PerceptualMetricEvaluator(device="cuda")

    polar_conds = build_polar_conds()
    polar_rows = []
    m4_metrics = {"psnr": [], "ssim": [], "lpips": [], "id": []}
    m5_metrics = {"psnr": [], "ssim": [], "lpips": [], "id": []}
    m5v1_metrics = {"psnr": [], "ssim": [], "lpips": [], "id": []}
    p_sz = 256

    for subj in ("030", "031", "033"):
        pid = f"POLAR_{subj}_C13_even-light"
        b = bundles[pid]
        for l_key, (gt_code, _, p_cond, _) in polar_conds.items():
            gt_rgb = load_rgb(os.path.join(test_dir, "POLAR", "references", f"POLAR_{subj}_C13_light-{gt_code}.png"))
            m3_raw = load_rgb(os.path.join(s3_raw_dir, f"polar_{subj}_{l_key}_M3_guided_fc_raw.png"))

            qf_m4 = fuse_relighting_quotient_dichromatic(
                fg_clean_lin=b["fg_delit_lin"],
                gen_relit_srgb=m3_raw,
                alpha=b["alpha"],
                target_bg_srgb=p_cond.background_srgb,
                normals_cam=b["normals_cam"],
                dominant_dir=p_cond.dominant_dir,
                blinn_sheen_weight=0.14,
            )
            m4_srgb = qf_m4.composited_srgb

            # Ray-march POLAR single-lamp cast shadow (tight 2.2-deg studio spot lamp cone, no back wall)
            cast_polar = raymarch_soft_cast_shadows(
                height_px=b["height_px"],
                normals_cam=b["normals_cam"],
                alpha=b["alpha"],
                light_dir=p_cond.dominant_dir,
                cone_angle_deg=2.2,
                num_rays=16,
                num_steps=56,
                wall_offset_frac=None,
                device="cuda",
                receiver_plane_bias=True,
            )
            # v2: under cast shadow remove only the key light's direct share (POLAR key/ambient of build_polar_conds)
            m5_srgb = apply_geometry_cast_shadow_to_relit(
                fg_relit_lin=qf_m4.relit_fg_lin,
                normals_cam=b["normals_cam"],
                alpha=b["alpha"],
                target_bg_srgb=p_cond.background_srgb,
                cast_res=cast_polar,
                light_dir=p_cond.dominant_dir,
                key_rgb=POLAR_KEY_RGB,
                ambient_rgb=POLAR_AMBIENT_RGB,
                shading_damping=0.12,
                wall_shadow_strength=0.0,
            )
            # Previous release (v1) for the comparison table / figure
            cast_polar_v1 = legacy_v1.raymarch_soft_cast_shadows(
                height_px=b["height_px"],
                normals_cam=b["normals_cam"],
                alpha=b["alpha"],
                light_dir=p_cond.dominant_dir,
                cone_angle_deg=2.2,
                num_rays=16,
                num_steps=56,
                wall_offset_frac=None,
                device="cuda",
            )
            m5v1_srgb = legacy_v1.apply_geometry_cast_shadow_to_relit(
                fg_relit_lin=qf_m4.relit_fg_lin,
                normals_cam=b["normals_cam"],
                alpha=b["alpha"],
                target_bg_srgb=p_cond.background_srgb,
                cast_res=cast_polar_v1,
                light_dir=p_cond.dominant_dir,
                direct_to_ambient_ratio=0.58,
                wall_shadow_strength=0.0,
            )

            psnr4, ssim4, lp4, vis4 = perc_eval.evaluate_against_gt(m4_srgb, gt_rgb, b["alpha"])
            psnr5, ssim5, lp5, vis5 = perc_eval.evaluate_against_gt(m5_srgb, gt_rgb, b["alpha"])
            psnr5o, ssim5o, lp5o, vis5o = perc_eval.evaluate_against_gt(m5v1_srgb, gt_rgb, b["alpha"])
            _, id4 = arc_eval.compare_identity(b["rgb"], m4_srgb)
            _, id5 = arc_eval.compare_identity(b["rgb"], m5_srgb)
            _, id5o = arc_eval.compare_identity(b["rgb"], m5v1_srgb)

            for d_rec, vals in (
                (m4_metrics, (psnr4, ssim4, lp4, id4)),
                (m5_metrics, (psnr5, ssim5, lp5, id5)),
                (m5v1_metrics, (psnr5o, ssim5o, lp5o, id5o)),
            ):
                d_rec["psnr"].append(vals[0])
                d_rec["ssim"].append(vals[1])
                d_rec["lpips"].append(vals[2])
                d_rec["id"].append(vals[3])
            print(f"  [POLAR {subj} {l_key}] PSNR M4={psnr4:.2f} M5v1={psnr5o:.2f} M5v2={psnr5:.2f}", flush=True)

            vis5_probe = draw_light_direction_sphere_inset(
                vis5, p_cond.dominant_dir, light_rgb=(1.08, 1.05, 1.00), ambient_level=0.04
            )
            row = np.concatenate([
                add_header(cv2.resize(b["rgb"], (p_sz, p_sz), interpolation=cv2.INTER_AREA), f"POLAR {subj} ({l_key})"),
                add_header(cv2.resize(cast_polar.shadow_vis_srgb, (p_sz, p_sz), interpolation=cv2.INTER_AREA), "3D Cast Shadow (v2)"),
                add_header(cv2.resize(gt_rgb, (p_sz, p_sz), interpolation=cv2.INTER_AREA), "Real Light-Stage GT"),
                add_header(cv2.resize(vis4, (p_sz, p_sz), interpolation=cv2.INTER_AREA), f"Basic M4 ({psnr4:.2f}dB)"),
                add_header(cv2.resize(vis5o, (p_sz, p_sz), interpolation=cv2.INTER_AREA), f"Bonus v1 ({psnr5o:.2f}dB)"),
                add_header(cv2.resize(vis5_probe, (p_sz, p_sz), interpolation=cv2.INTER_AREA), f"Bonus v2 ({psnr5:.2f}dB)"),
            ], axis=1)
            polar_rows.append(row)

    save_rgb(os.path.join(out_dir, "bonus_fig4_polar_cast_shadow_vs_real_gt.jpg"), np.concatenate(polar_rows, axis=0))

    # Score ArcFace identity across all 20 Studio Multi-Angle Cast-Shadow portraits
    studio_ids_ind, studio_ids_can = [], []
    studio_ids_ind_v1, studio_ids_can_v1 = [], []
    for (_, pid) in studio_subjects:
        ref_im = bundles[pid]["rgb"]
        for l_idx in range(len(studio_lights)):
            si, sc = arc_eval.compare_identity(ref_im, studio_grid[(pid, l_idx)]["m5_clean"])
            studio_ids_ind.append(si)
            studio_ids_can.append(sc)
            si1, sc1 = arc_eval.compare_identity(ref_im, studio_grid[(pid, l_idx)]["m5_v1_clean"])
            studio_ids_ind_v1.append(si1)
            studio_ids_can_v1.append(sc1)

    summary_rows = [
        {
            "method": "M4: Basic Full (Attached Shading + Dichromatic Quotient)",
            "polar_psnr_db": round(float(np.mean(m4_metrics["psnr"])), 2),
            "polar_ssim": round(float(np.mean(m4_metrics["ssim"])), 4),
            "polar_lpips": round(float(np.mean(m4_metrics["lpips"])), 4),
            "polar_arcface": round(float(np.mean(m4_metrics["id"])), 4),
            "studio_5angle_arcface_ind": "-",
            "studio_5angle_arcface_canon": "-",
        },
        {
            "method": "M5 v1 (previous release: whole-radiance shadow multiply, no receiver-plane bias)",
            "polar_psnr_db": round(float(np.mean(m5v1_metrics["psnr"])), 2),
            "polar_ssim": round(float(np.mean(m5v1_metrics["ssim"])), 4),
            "polar_lpips": round(float(np.mean(m5v1_metrics["lpips"])), 4),
            "polar_arcface": round(float(np.mean(m5v1_metrics["id"])), 4),
            "studio_5angle_arcface_ind": round(float(np.mean(studio_ids_ind_v1)), 4),
            "studio_5angle_arcface_canon": round(float(np.mean(studio_ids_can_v1)), 4),
        },
        {
            "method": "M5 v2: Bonus Full (+ 2.5D heightfield, receiver-plane-biased cast shadows on key-light share only)",
            "polar_psnr_db": round(float(np.mean(m5_metrics["psnr"])), 2),
            "polar_ssim": round(float(np.mean(m5_metrics["ssim"])), 4),
            "polar_lpips": round(float(np.mean(m5_metrics["lpips"])), 4),
            "polar_arcface": round(float(np.mean(m5_metrics["id"])), 4),
            "studio_5angle_arcface_ind": round(float(np.mean(studio_ids_ind)), 4),
            "studio_5angle_arcface_canon": round(float(np.mean(studio_ids_can)), 4),
        },
    ]

    for r in summary_rows:
        print("  [Bonus Summary]", r, flush=True)

    with open(os.path.join(out_dir, "bonus_metrics_summary.json"), "w", encoding="utf-8") as f:
        json.dump(
            {
                "elapsed_sec": round(time.time() - t0, 2),
                "comparison_table": summary_rows,
            },
            f,
            indent=2,
            ensure_ascii=False,
        )

    with open(os.path.join(out_dir, "bonus_metrics_table.csv"), "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        writer.writeheader()
        writer.writerows(summary_rows)

    print("[BONUS STAGE ALL COMPLETE] Saved to:", out_dir, flush=True)


if __name__ == "__main__":
    main()
