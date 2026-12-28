"""
Stage 2 End-to-End Runner:
  1. Runs offline `BiRefNet-portrait` hair-level soft matting + closed-form Tikhonov
     linear-radiance foreground color decontamination across all 19 input portraits
     (8 CFD + 8 FFHQ + 3 POLAR).
  2. Runs offline `DSINE` 3D portrait surface normal estimation with automatic
     camera-coordinate sign calibration (+X right, +Y up, +Z toward camera).
  3. Saves per-portrait precomputed Stage-2 feature packs (.npz + PNGs) for Stage 3.
  4. Generates three report-ready visual verification & ablation figures:
       - `ablation_hair_edge_decontamination.jpg` (with 3x hair-fringe zoom-in comparison)
       - `overview_normals_and_3d_sh_relighting_priors.jpg`
       - `verify_polar_3d_normal_sh_vs_gt.jpg` (paired against real Light-Stage +-36 deg GT)
"""

import glob
import json
import os
import time
import cv2
import numpy as np
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

from foreground_matting import (
    PortraitMattingExtractor,
    composite_linear,
    decontaminate_foreground,
)
from lighting_adapter import (
    from_directional_light,
    from_hdr_environment,
    srgb_to_linear,
)
from normal_and_sh_prior import (
    PortraitNormalEstimator,
    build_delit_intrinsic_foreground,
    estimate_input_portrait_sh,
    render_physical_sh_prior_relit,
    restore_clipped_skin_highlights,
)


def put_label(img_rgb: np.ndarray, text: str, xy=(10, 26), scale=0.58) -> np.ndarray:
    out = img_rgb.copy()
    cv2.putText(out, text, (xy[0] + 1, xy[1] + 1), cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(out, text, xy, cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), 1, cv2.LINE_AA)
    return out


def crop_hair_zoom(img_rgb: np.ndarray, alpha: np.ndarray, out_size: int = 280) -> np.ndarray:
    """Find a hair-boundary region in the upper half of the portrait with rich semi-transparent strands."""
    h, w = alpha.shape
    band = ((alpha > 0.12) & (alpha < 0.88)).astype(np.float32)
    # Focus on upper 45% (hair crown / side hair fringes)
    band[int(h * 0.48):, :] = 0.0
    patch = max(96, int(min(h, w) * 0.18))
    density = cv2.boxFilter(band, ddepth=-1, ksize=(patch, patch), normalize=True)
    # Mask border so patch stays fully inside frame
    half = patch // 2 + 2
    density[:half, :] = -1.0
    density[h - half:, :] = -1.0
    density[:, :half] = -1.0
    density[:, w - half:] = -1.0
    cy, cx = np.unravel_index(int(np.argmax(density)), density.shape)
    y0, y1 = cy - patch // 2, cy + patch // 2
    x0, x1 = cx - patch // 2, cx + patch // 2
    crop = img_rgb[y0:y1, x0:x1]
    zoom = cv2.resize(crop, (out_size, out_size), interpolation=cv2.INTER_NEAREST)
    return zoom, (x0, y0, x1, y1)


def collect_19_input_portraits(test_root: str):
    items = []
    for p in sorted(glob.glob(os.path.join(test_root, "CFD", "*.jpg"))):
        items.append(("CFD", os.path.splitext(os.path.basename(p))[0], p))
    for p in sorted(glob.glob(os.path.join(test_root, "FFHQ", "*.png"))):
        items.append(("FFHQ", os.path.splitext(os.path.basename(p))[0], p))
    for p in sorted(glob.glob(os.path.join(test_root, "POLAR", "inputs", "*.png"))):
        items.append(("POLAR", os.path.splitext(os.path.basename(p))[0], p))
    return items


def main() -> None:
    t0 = time.time()
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    test_root = os.path.join(root, "data", "portrait-relighting-test")
    hdr_root = os.path.join(root, "data", "portrait-relighting-indoor-hdr")
    out_root = os.path.join(root, "outputs", "stage2_matting_normals_prior")
    cache_pack_dir = os.path.join(out_root, "portrait_cache")
    alpha_dir = os.path.join(out_root, "alphas")
    fg_dir = os.path.join(out_root, "decontaminated_fg")
    norm_dir = os.path.join(out_root, "normals")
    for d in (out_root, cache_pack_dir, alpha_dir, fg_dir, norm_dir):
        os.makedirs(d, exist_ok=True)

    portraits = collect_19_input_portraits(test_root)
    assert len(portraits) == 19, f"Expected 19 input portraits, found {len(portraits)}"
    print(f"[Stage 2] Processing {len(portraits)} portraits...")

    # Step A: Run BiRefNet-portrait matting + linear color decontamination, then free GPU VRAM
    print("[Step A] Running BiRefNet-portrait soft matting + edge color decontamination...", flush=True)
    matter = PortraitMattingExtractor(weights_root=os.path.join(root, "weights"), backend="birefnet", device="cuda")

    records = {}
    for subset, pid, path in portraits:
        bgr = cv2.imread(path, cv2.IMREAD_COLOR)
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        alpha = matter.extract_alpha(rgb)
        dec = decontaminate_foreground(rgb, alpha, lambda0=0.08)

        cv2.imwrite(os.path.join(alpha_dir, f"{pid}_alpha.png"), np.round(dec.alpha * 255.0).astype(np.uint8))
        cv2.imwrite(os.path.join(fg_dir, f"{pid}_fg_clean.png"), cv2.cvtColor(dec.fg_decontaminated_srgb, cv2.COLOR_RGB2BGR))

        records[pid] = {
            "subset": subset,
            "path": path,
            "rgb": rgb,
            "alpha": dec.alpha,
            "fg_clean_lin": dec.fg_decontaminated_lin,
            "fg_clean_srgb": dec.fg_decontaminated_srgb,
            "halo_reduction_pct": dec.halo_energy_reduction_pct,
        }
        print(f"  [Matting OK] {pid} ({subset}): shape={rgb.shape}, halo_reduction={dec.halo_energy_reduction_pct:.1f}%", flush=True)

    del matter
    import torch
    torch.cuda.empty_cache()

    # Step B: Run DSINE 3D surface normal estimation + input SH shading estimation
    print("[Step B] Running DSINE 3D surface normal estimation...", flush=True)
    norm_est = PortraitNormalEstimator(torch_home=os.path.join(root, "cache", "torch"), device="cuda")

    for subset, pid, _ in portraits:
        rec = records[pid]
        normals_cam, norm_vis = norm_est.predict_normals(rec["rgb"], rec["alpha"])
        fg_restored = restore_clipped_skin_highlights(rec["fg_clean_lin"], normals_cam, rec["alpha"])
        c_in, shading_in = estimate_input_portrait_sh(fg_restored, normals_cam, rec["alpha"])
        fg_delit = build_delit_intrinsic_foreground(rec["fg_clean_lin"], normals_cam, rec["alpha"], shading_in)

        cv2.imwrite(os.path.join(norm_dir, f"{pid}_normals.png"), cv2.cvtColor(norm_vis, cv2.COLOR_RGB2BGR))
        np.savez_compressed(
            os.path.join(cache_pack_dir, f"{pid}_stage2.npz"),
            alpha=rec["alpha"].astype(np.float16),
            fg_clean_lin=fg_restored.astype(np.float16),
            fg_delit_lin=fg_delit.astype(np.float16),
            normals_cam=normals_cam.astype(np.float16),
            shading_in_lin=shading_in.astype(np.float16),
            c_in=c_in,
        )
        rec["fg_clean_lin"] = fg_restored
        rec["fg_delit_lin"] = fg_delit
        rec["normals_cam"] = normals_cam
        rec["norm_vis"] = norm_vis
        rec["shading_in"] = shading_in
        print(f"  [Normals & Delight OK] {pid}: front_nz_mean={float(normals_cam[..., 2][rec['alpha'] > 0.5].mean()):.3f}", flush=True)

    del norm_est
    torch.cuda.empty_cache()

    # Step C: Build Figure 1 — Hair-Edge Color Decontamination Ablation (with 3x Zoom-In)
    print("[Step C] Generating Figure 1: Hair-edge decontamination ablation...", flush=True)
    dark_studio_cond = from_hdr_environment(
        os.path.join(hdr_root, "studio_small_01_2k.exr"), yaw_deg=0.0, bg_size=768, fov_deg=55.0
    )
    ablation_ids = ["CFD_AF_216_NT", "CFD_WF_037_NT", "FFHQ_00002", "FFHQ_00432"]
    ab_rows = []
    cell = 280
    for pid in ablation_ids:
        rec = records[pid]
        rgb_lin = srgb_to_linear(rec["rgb"])
        naive_comp = composite_linear(rgb_lin, dark_studio_cond.background_bokeh_srgb, rec["alpha"])
        clean_comp = composite_linear(rec["fg_clean_lin"], dark_studio_cond.background_bokeh_srgb, rec["alpha"])

        z_naive, box = crop_hair_zoom(naive_comp, rec["alpha"], out_size=cell)
        x0, y0, x1, y1 = box
        z_clean = cv2.resize(clean_comp[y0:y1, x0:x1], (cell, cell), interpolation=cv2.INTER_NEAREST)

        # Draw zoom box on original input thumbnail
        in_box = rec["rgb"].copy()
        cv2.rectangle(in_box, (x0, y0), (x1, y1), (40, 220, 80), 3)
        c_in_img = put_label(cv2.resize(in_box, (cell, cell), interpolation=cv2.INTER_AREA), f"{pid} Input")
        a_rgb = np.repeat(np.round(rec["alpha"] * 255.0).astype(np.uint8)[..., None], 3, axis=-1)
        c_alpha = put_label(cv2.resize(a_rgb, (cell, cell), interpolation=cv2.INTER_AREA), "Soft Alpha (BiRefNet)")
        c_naive = put_label(cv2.resize(naive_comp, (cell, cell), interpolation=cv2.INTER_AREA), "Naive Composite (Halo)")
        c_clean = put_label(cv2.resize(clean_comp, (cell, cell), interpolation=cv2.INTER_AREA), "Decontaminated (Clean)")
        c_z_naive = put_label(z_naive, "Zoom: Naive (White Halo)")
        c_z_clean = put_label(z_clean, f"Zoom: Clean (-{rec['halo_reduction_pct']:.0f}% bleed)")
        ab_rows.append(np.concatenate([c_in_img, c_alpha, c_naive, c_clean, c_z_naive, c_z_clean], axis=1))

    fig1 = np.concatenate(ab_rows, axis=0)
    cv2.imwrite(
        os.path.join(out_root, "ablation_hair_edge_decontamination.jpg"),
        cv2.cvtColor(fig1, cv2.COLOR_RGB2BGR),
        [cv2.IMWRITE_JPEG_QUALITY, 95],
    )

    # Step D: Build Figure 2 — 3D Normals & Multi-HDR Spherical Harmonics Relighting Priors
    print("[Step D] Generating Figure 2: 3D Normals & Multi-HDR SH Relighting Priors...", flush=True)
    hdr_conds = [
        ("Octabox Side+90", from_hdr_environment(os.path.join(hdr_root, "story_studio_04_2k.exr"), yaw_deg=0.0, bg_size=768)),
        ("Warm Office", from_hdr_environment(os.path.join(hdr_root, "poly_haven_studio_2k.exr"), yaw_deg=90.0, bg_size=768)),
        ("Cool Studio-90", from_hdr_environment(os.path.join(hdr_root, "blocky_photo_studio_2k.exr"), yaw_deg=-90.0, bg_size=768)),
    ]
    demo_ids = ["CFD_AF_216_NT", "CFD_BM_022_NT", "CFD_WM_225_NT", "FFHQ_00143", "FFHQ_00581", "FFHQ_00768"]
    sh_rows = []
    t_sz = 256
    for pid in demo_ids:
        rec = records[pid]
        cols = [
            put_label(cv2.resize(rec["rgb"], (t_sz, t_sz), interpolation=cv2.INTER_AREA), f"{pid} Input"),
            put_label(cv2.resize(rec["norm_vis"], (t_sz, t_sz), interpolation=cv2.INTER_AREA), "3D Normals (DSINE)"),
        ]
        for idx, (tag, hcond) in enumerate(hdr_conds):
            s_vis, _, comp = render_physical_sh_prior_relit(
                rec["fg_clean_lin"], rec["normals_cam"], rec["alpha"], rec["shading_in"], hcond, use_bokeh_bg=True
            )
            if idx == 0:
                cols.append(put_label(cv2.resize(s_vis, (t_sz, t_sz), interpolation=cv2.INTER_AREA), f"3D SH Shading ({tag})"))
            cols.append(put_label(cv2.resize(comp, (t_sz, t_sz), interpolation=cv2.INTER_AREA), f"SH Prior: {tag}"))
        sh_rows.append(np.concatenate(cols, axis=1))

    fig2 = np.concatenate(sh_rows, axis=0)
    cv2.imwrite(
        os.path.join(out_root, "overview_normals_and_3d_sh_relighting_priors.jpg"),
        cv2.cvtColor(fig2, cv2.COLOR_RGB2BGR),
        [cv2.IMWRITE_JPEG_QUALITY, 94],
    )

    # Step E: Build Figure 3 — POLAR Calibrated +-36 deg Directional Relighting vs Real Light-Stage GT
    print("[Step E] Generating Figure 3: POLAR +-36 deg physical SH prior vs Light-Stage GT...", flush=True)
    # Darkroom Light-Stage single directional lamp has minimal room bounce (~0.02 ambient)
    polar_left = from_directional_light(
        elevation_deg=0.0, azimuth_deg=-36.0, light_rgb=(1.05, 1.02, 0.98), ambient_rgb=(0.02, 0.02, 0.02), name="POLAR_-36"
    )
    polar_right = from_directional_light(
        elevation_deg=0.0, azimuth_deg=+36.0, light_rgb=(1.05, 1.02, 0.98), ambient_rgb=(0.02, 0.02, 0.02), name="POLAR_+36"
    )

    polar_rows = []
    polar_metrics = []
    p_sz = 280
    for subj in ("030", "031", "033"):
        pid = f"POLAR_{subj}_C13_even-light"
        rec = records[pid]
        gt_l_path = os.path.join(test_root, "POLAR", "references", f"POLAR_{subj}_C13_light-000083.png")
        gt_r_path = os.path.join(test_root, "POLAR", "references", f"POLAR_{subj}_C13_light-000088.png")
        gt_l = cv2.cvtColor(cv2.imread(gt_l_path), cv2.COLOR_BGR2RGB)
        gt_r = cv2.cvtColor(cv2.imread(gt_r_path), cv2.COLOR_BGR2RGB)

        _, _, pred_l = render_physical_sh_prior_relit(
            rec["fg_clean_lin"], rec["normals_cam"], rec["alpha"], rec["shading_in"], polar_left, use_bokeh_bg=False
        )
        _, _, pred_r = render_physical_sh_prior_relit(
            rec["fg_clean_lin"], rec["normals_cam"], rec["alpha"], rec["shading_in"], polar_right, use_bokeh_bg=False
        )

        # Exposure-aligned foreground PSNR & SSIM against real Light-Stage capture
        fg_mask = rec["alpha"] > 0.5
        for side, pred, gt in (("left_-36", pred_l, gt_l), ("right_+36", pred_r, gt_r)):
            p_f = pred.astype(np.float32) / 255.0
            g_f = gt.astype(np.float32) / 255.0
            # Scalar exposure alignment on foreground (standard relighting evaluation protocol)
            scale = float(np.sum(p_f[fg_mask] * g_f[fg_mask]) / np.maximum(np.sum(p_f[fg_mask] ** 2), 1e-6))
            p_aligned = np.clip(p_f * scale, 0.0, 1.0)
            # Zero out background so only portrait foreground is scored
            p_eval = p_aligned * rec["alpha"][..., None]
            g_eval = g_f * rec["alpha"][..., None]
            psnr = float(peak_signal_noise_ratio(g_eval, p_eval, data_range=1.0))
            ssim = float(structural_similarity(g_eval, p_eval, channel_axis=-1, data_range=1.0))
            polar_metrics.append({"subject": subj, "light": side, "psnr_db": round(psnr, 2), "ssim": round(ssim, 4)})
            if side == "left_-36":
                pred_l_vis = np.round(p_eval * 255.0).astype(np.uint8)
            else:
                pred_r_vis = np.round(p_eval * 255.0).astype(np.uint8)

        row = np.concatenate([
            put_label(cv2.resize(rec["rgb"], (p_sz, p_sz), interpolation=cv2.INTER_AREA), f"POLAR {subj} Even Input"),
            put_label(cv2.resize(rec["norm_vis"], (p_sz, p_sz), interpolation=cv2.INTER_AREA), "3D Normals (DSINE)"),
            put_label(cv2.resize(gt_l, (p_sz, p_sz), interpolation=cv2.INTER_AREA), "Real GT (-36d Left)"),
            put_label(cv2.resize(pred_l_vis, (p_sz, p_sz), interpolation=cv2.INTER_AREA), "Physical 3D-SH (-36d)"),
            put_label(cv2.resize(gt_r, (p_sz, p_sz), interpolation=cv2.INTER_AREA), "Real GT (+36d Right)"),
            put_label(cv2.resize(pred_r_vis, (p_sz, p_sz), interpolation=cv2.INTER_AREA), "Physical 3D-SH (+36d)"),
        ], axis=1)
        polar_rows.append(row)

    fig3 = np.concatenate(polar_rows, axis=0)
    cv2.imwrite(
        os.path.join(out_root, "verify_polar_3d_normal_sh_vs_gt.jpg"),
        cv2.cvtColor(fig3, cv2.COLOR_RGB2BGR),
        [cv2.IMWRITE_JPEG_QUALITY, 95],
    )

    summary = {
        "num_portraits_processed": len(portraits),
        "elapsed_sec": round(time.time() - t0, 2),
        "mean_cfd_ffhq_halo_reduction_pct": round(
            float(np.mean([records[pid]["halo_reduction_pct"] for sub, pid, _ in portraits if sub in ("CFD", "FFHQ")])), 2
        ),
        "polar_physical_sh_baseline_metrics": polar_metrics,
        "polar_mean_psnr_db": round(float(np.mean([m["psnr_db"] for m in polar_metrics])), 2),
        "polar_mean_ssim": round(float(np.mean([m["ssim"] for m in polar_metrics])), 4),
    }
    with open(os.path.join(out_root, "stage2_metrics_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print("[Stage 2 Complete]", json.dumps(summary, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
