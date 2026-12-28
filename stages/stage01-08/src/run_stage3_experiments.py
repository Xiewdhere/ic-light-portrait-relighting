"""
Stage 3 Complete 4-Method Ablation & Evaluation Runner (DIP 2026 Project Q2):
Supports two decoupled stages so multi-GPU parallel diffusion generation caches every raw
output PNG to disk, and evaluation/fusion/figure-rendering runs in seconds:
  - `--mode generate --shard K --num-shards N`:
      Runs shard K of N across all 42 IC-Light (`fbc` & `fc`) tasks, saving lossless PNGs
      into `outputs/stage3_final_ablation/raw_cache/`.
  - `--mode evaluate`:
      Loads cached diffusion PNGs, runs Cross-Guided Linear-Radiance Dichromatic Quotient
      Fidelity Fusion (M4), computes ArcFace Identity Similarity + POLAR PSNR/SSIM/LPIPS
      across M1/M2/M3/M4, saves JSON/CSV tables, and renders 4 report-ready visual figures.
"""

import argparse
import csv
import json
import os
import time
import cv2
import numpy as np
import torch

from arcface_and_metrics import ArcFaceEvaluator, PerceptualMetricEvaluator
from foreground_matting import PortraitMattingExtractor, composite_linear
from iclight_relighter import ICLightEngine, make_grey127_foreground
from lighting_adapter import (
    from_directional_light,
    from_hdr_environment,
    linear_to_srgb,
    srgb_to_linear,
)
from normal_and_sh_prior import render_physical_sh_prior_relit
from quotient_fidelity_fusion import fuse_relighting_quotient_dichromatic


HDR_CASES = [
    ("CFD", "CFD_AF_216_NT", "story_studio_04_2k.exr", 0.0, "soft octabox studio key light from right, detailed face"),
    ("CFD", "CFD_BM_022_NT", "poly_haven_studio_2k.exr", 90.0, "warm wooden indoor office window illumination, detailed face"),
    ("CFD", "CFD_WF_037_NT", "studio_small_01_2k.exr", 0.0, "dramatic studio lighting, subtle rim light, detailed face"),
    ("CFD", "CFD_WM_225_NT", "blocky_photo_studio_2k.exr", -90.0, "cool daylight side window lighting in studio, detailed face"),
    ("CFD", "CFD_LF_244_NT", "art_studio_2k.exr", 180.0, "warm art studio skylight and window light, detailed face"),
    ("CFD", "CFD_AM_252_NT", "pav_studio_03_2k.exr", 90.0, "soft diffused photography studio lighting, detailed face"),
    ("FFHQ", "FFHQ_00143", "story_studio_04_2k.exr", 0.0, "soft octabox studio key light from right, detailed face"),
    ("FFHQ", "FFHQ_00432", "studio_small_01_2k.exr", 0.0, "dramatic studio key light and hair rim light, detailed face"),
    ("FFHQ", "FFHQ_00581", "poly_haven_studio_2k.exr", 90.0, "warm indoor office illumination, detailed face"),
    ("FFHQ", "FFHQ_00768", "blocky_photo_studio_2k.exr", -90.0, "cool side window studio illumination, detailed face"),
    ("FFHQ", "FFHQ_00002", "art_studio_2k.exr", 180.0, "natural art studio daylight, detailed face"),
    ("FFHQ", "FFHQ_00395", "pav_studio_03_2k.exr", 90.0, "clean studio softbox illumination, detailed face"),
]

ROT_YAWS = (0.0, 60.0, 120.0, 180.0, 240.0, 300.0)
ROT_PID = "FFHQ_00432"


def put_label(img_rgb: np.ndarray, text: str, xy=(10, 25), scale=0.54) -> np.ndarray:
    out = img_rgb.copy()
    cv2.putText(out, text, (xy[0] + 1, xy[1] + 1), cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(out, text, xy, cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), 1, cv2.LINE_AA)
    return out


def make_2d_ramp(width: int, height: int, side: str) -> np.ndarray:
    grad = np.linspace(255, 0, width, dtype=np.float32) if side == "left" else np.linspace(0, 255, width, dtype=np.float32)
    plane = np.tile(grad[None, :], (height, 1))
    return np.stack([plane] * 3, axis=-1).astype(np.uint8)


def save_rgb(path: str, rgb: np.ndarray) -> None:
    cv2.imwrite(path, cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))


def load_rgb(path: str) -> np.ndarray:
    im = cv2.imread(path, cv2.IMREAD_COLOR)
    if im is None:
        raise FileNotFoundError(f"Missing cached image: {path}")
    return cv2.cvtColor(im, cv2.COLOR_BGR2RGB)


def load_portrait_stage2_bundle(root: str, subset: str, pid: str):
    test_dir = os.path.join(root, "data", "portrait-relighting-test")
    if subset == "CFD":
        img_path = os.path.join(test_dir, "CFD", f"{pid}.jpg")
    elif subset == "FFHQ":
        img_path = os.path.join(test_dir, "FFHQ", f"{pid}.png")
    else:
        img_path = os.path.join(test_dir, "POLAR", "inputs", f"{pid}.png")

    rgb = cv2.cvtColor(cv2.imread(img_path), cv2.COLOR_BGR2RGB)
    pack = np.load(os.path.join(root, "outputs", "stage2_matting_normals_prior", "portrait_cache", f"{pid}_stage2.npz"))
    alpha = pack["alpha"].astype(np.float32)
    fg_clean_lin = pack["fg_clean_lin"].astype(np.float32)
    fg_delit_lin = pack["fg_delit_lin"].astype(np.float32) if "fg_delit_lin" in pack else fg_clean_lin
    normals_cam = pack["normals_cam"].astype(np.float32)
    shading_in_lin = pack["shading_in_lin"].astype(np.float32)
    fg_clean_srgb = linear_to_srgb(fg_clean_lin)
    fg_delit_srgb = linear_to_srgb(fg_delit_lin)
    return {
        "pid": pid,
        "subset": subset,
        "rgb": rgb,
        "alpha": alpha,
        "fg_clean_lin": fg_clean_lin,
        "fg_delit_lin": fg_delit_lin,
        "fg_clean_srgb": fg_clean_srgb,
        "fg_delit_srgb": fg_delit_srgb,
        "normals_cam": normals_cam,
        "shading_in": shading_in_lin,
    }


def build_polar_conds():
    return {
        "left_-36": (
            "000083",
            "left",
            from_directional_light(0.0, -36.0, light_rgb=(1.08, 1.05, 1.00), ambient_rgb=(0.02, 0.02, 0.02), name="POLAR_-36"),
            "single directional studio key light from left in dark room, crisp facial shading, detailed face",
        ),
        "right_+36": (
            "000088",
            "right",
            from_directional_light(0.0, +36.0, light_rgb=(1.08, 1.05, 1.00), ambient_rgb=(0.02, 0.02, 0.02), name="POLAR_+36"),
            "single directional studio key light from right in dark room, crisp facial shading, detailed face",
        ),
    }


def load_all_needed_bundles(root: str):
    needed = set((sub, pid) for sub, pid, *_ in HDR_CASES)
    for subj in ("030", "031", "033"):
        needed.add(("POLAR", f"POLAR_{subj}_C13_even-light"))
    return {pid: load_portrait_stage2_bundle(root, sub, pid) for sub, pid in sorted(needed)}


def run_generate(root: str, shard: int, num_shards: int) -> None:
    hdr_dir = os.path.join(root, "data", "portrait-relighting-indoor-hdr")
    raw_v1_dir = os.path.join(root, "outputs", "stage3_final_ablation", "raw_cache")
    raw_dir = os.path.join(root, "outputs", "stage3_final_ablation", "raw_cache_v2")
    os.makedirs(raw_dir, exist_ok=True)

    bundles = load_all_needed_bundles(root)

    # RMBG-1.4 naive foregrounds for Vanilla baseline
    rmbg = PortraitMattingExtractor(weights_root=os.path.join(root, "weights"), backend="rmbg14", device="cuda")
    for pid, b in bundles.items():
        a_rmbg = rmbg.extract_alpha(b["rgb"])
        b["fg127_vanilla"] = make_grey127_foreground(b["rgb"], a_rmbg)
        b["fg127_clean"] = make_grey127_foreground(b["fg_delit_srgb"], b["alpha"])
    del rmbg
    torch.cuda.empty_cache()

    hdr_cond_cache = {}
    for sub, pid, exr_name, yaw, prompt in HDR_CASES:
        ckey = (exr_name, yaw)
        if ckey not in hdr_cond_cache:
            hdr_cond_cache[ckey] = from_hdr_environment(os.path.join(hdr_dir, exr_name), yaw_deg=yaw, bg_size=768, fov_deg=55.0)

    # 1) Sharded `fbc` tasks (12 total) — reuse immutable Vanilla M2 cache if already present
    my_fbc = [idx for idx in range(len(HDR_CASES)) if (idx % num_shards) == shard]
    need_fbc = [
        idx for idx in my_fbc
        if not os.path.exists(os.path.join(raw_dir, f"hdr_{idx:02d}_M2_vanilla_fbc.png"))
        and not os.path.exists(os.path.join(raw_v1_dir, f"hdr_{idx:02d}_M2_vanilla_fbc.png"))
    ]
    for idx in my_fbc:
        v1_p = os.path.join(raw_v1_dir, f"hdr_{idx:02d}_M2_vanilla_fbc.png")
        v2_p = os.path.join(raw_dir, f"hdr_{idx:02d}_M2_vanilla_fbc.png")
        if os.path.exists(v1_p) and not os.path.exists(v2_p):
            import shutil
            shutil.copy2(v1_p, v2_p)
    if need_fbc:
        ic_fbc = ICLightEngine(mode="fbc", weights_root=os.path.join(root, "weights"), device="cuda")
        for idx in need_fbc:
            sub, pid, exr_name, yaw, prompt = HDR_CASES[idx]
            out_p = os.path.join(raw_dir, f"hdr_{idx:02d}_M2_vanilla_fbc.png")
            cond = hdr_cond_cache[(exr_name, yaw)]
            out_fbc = ic_fbc.relight_fbc(
                fg_127_uint8=bundles[pid]["fg127_vanilla"],
                bg_uint8=cond.background_bokeh_srgb,
                prompt=prompt,
                steps=20,
                cfg=7.0,
                highres_denoise=0.45,
                seed=12345 + idx,
            )
            save_rgb(out_p, out_fbc)
            print(f"[Shard {shard}] fbc {idx+1}/12 done", flush=True)
        del ic_fbc
        torch.cuda.empty_cache()

    # 2) Build flat list of all 30 `fc` tasks and take shard slice
    polar_conds = build_polar_conds()
    fc_tasks = []
    for idx, (sub, pid, exr_name, yaw, prompt) in enumerate(HDR_CASES):
        fc_tasks.append(("hdr_guided", idx, pid, exr_name, yaw, prompt))
    for s_idx, subj in enumerate(("030", "031", "033")):
        for l_key in ("left_-36", "right_+36"):
            fc_tasks.append(("polar_vanilla", s_idx, subj, l_key))
            fc_tasks.append(("polar_guided", s_idx, subj, l_key))
    for r_idx, yaw in enumerate(ROT_YAWS):
        fc_tasks.append(("rot_360", r_idx, yaw))

    my_fc = [fc_tasks[i] for i in range(len(fc_tasks)) if (i % num_shards) == shard]
    if my_fc:
        ic_fc = ICLightEngine(mode="fc", weights_root=os.path.join(root, "weights"), device="cuda")
        for task in my_fc:
            kind = task[0]
            if kind == "hdr_guided":
                _, idx, pid, exr_name, yaw, prompt = task
                out_p = os.path.join(raw_dir, f"hdr_{idx:02d}_M3_guided_fc_raw.png")
                if not os.path.exists(out_p):
                    b = bundles[pid]
                    cond = hdr_cond_cache[(exr_name, yaw)]
                    _, _, m1_comp = render_physical_sh_prior_relit(
                        b["fg_clean_lin"], b["normals_cam"], b["alpha"], b["shading_in"], cond, use_bokeh_bg=True
                    )
                    m3_raw = ic_fc.relight_fc(
                        fg_127_uint8=b["fg127_clean"],
                        init_guide_uint8=m1_comp,
                        prompt=prompt,
                        steps=22,
                        cfg=2.0,
                        lowres_denoise=0.58,
                        highres_denoise=0.26,
                        seed=12345 + idx,
                    )
                    save_rgb(out_p, m3_raw)
                print(f"[Shard {shard}] hdr_guided {idx+1}/12 done", flush=True)

            elif kind == "polar_vanilla":
                _, s_idx, subj, l_key = task
                out_p = os.path.join(raw_dir, f"polar_{subj}_{l_key}_M2_vanilla_fc.png")
                v1_p = os.path.join(raw_v1_dir, f"polar_{subj}_{l_key}_M2_vanilla_fc.png")
                if os.path.exists(v1_p) and not os.path.exists(out_p):
                    import shutil
                    shutil.copy2(v1_p, out_p)
                if not os.path.exists(out_p):
                    pid = f"POLAR_{subj}_C13_even-light"
                    b = bundles[pid]
                    h, w = b["rgb"].shape[:2]
                    _, side_str, _, p_prompt = polar_conds[l_key]
                    m2_van = ic_fc.relight_fc(
                        fg_127_uint8=b["fg127_vanilla"],
                        init_guide_uint8=make_2d_ramp(w, h, side=side_str),
                        prompt=p_prompt,
                        steps=22,
                        cfg=2.0,
                        lowres_denoise=0.88,
                        highres_denoise=0.42,
                        seed=2026 + s_idx,
                    )
                    save_rgb(out_p, m2_van)
                print(f"[Shard {shard}] polar_vanilla {subj} {l_key} done", flush=True)

            elif kind == "polar_guided":
                _, s_idx, subj, l_key = task
                out_p = os.path.join(raw_dir, f"polar_{subj}_{l_key}_M3_guided_fc_raw.png")
                if not os.path.exists(out_p):
                    pid = f"POLAR_{subj}_C13_even-light"
                    b = bundles[pid]
                    _, _, p_cond, p_prompt = polar_conds[l_key]
                    _, _, m1_sh = render_physical_sh_prior_relit(
                        b["fg_clean_lin"], b["normals_cam"], b["alpha"], b["shading_in"], p_cond, use_bokeh_bg=False
                    )
                    m3_raw = ic_fc.relight_fc(
                        fg_127_uint8=b["fg127_clean"],
                        init_guide_uint8=m1_sh,
                        prompt=p_prompt,
                        steps=22,
                        cfg=2.0,
                        lowres_denoise=0.56,
                        highres_denoise=0.24,
                        seed=2026 + s_idx,
                    )
                    save_rgb(out_p, m3_raw)
                print(f"[Shard {shard}] polar_guided {subj} {l_key} done", flush=True)

            elif kind == "rot_360":
                _, r_idx, yaw = task
                out_p = os.path.join(raw_dir, f"rot360_{r_idx:02d}_yaw{int(yaw):03d}_M3_raw.png")
                if not os.path.exists(out_p):
                    rot_b = bundles[ROT_PID]
                    r_cond = from_hdr_environment(
                        os.path.join(hdr_dir, "story_studio_04_2k.exr"), yaw_deg=yaw, bg_size=768, fov_deg=55.0
                    )
                    _, _, r_m1 = render_physical_sh_prior_relit(
                        rot_b["fg_clean_lin"], rot_b["normals_cam"], rot_b["alpha"], rot_b["shading_in"], r_cond, use_bokeh_bg=True
                    )
                    r_m3_raw = ic_fc.relight_fc(
                        fg_127_uint8=rot_b["fg127_clean"],
                        init_guide_uint8=r_m1,
                        prompt="soft studio octabox portrait lighting, natural skin sheen, hair rim light, detailed face",
                        steps=22,
                        cfg=2.0,
                        lowres_denoise=0.58,
                        highres_denoise=0.26,
                        seed=8888,
                    )
                    save_rgb(out_p, r_m3_raw)
                print(f"[Shard {shard}] rot_360 yaw={int(yaw)} done", flush=True)

        del ic_fc
        torch.cuda.empty_cache()


def run_evaluate(root: str) -> None:
    t0 = time.time()
    hdr_dir = os.path.join(root, "data", "portrait-relighting-indoor-hdr")
    test_dir = os.path.join(root, "data", "portrait-relighting-test")
    out_dir = os.path.join(root, "outputs", "stage3_final_ablation")
    raw_dir = os.path.join(out_dir, "raw_cache_v2")
    indiv_dir = os.path.join(out_dir, "samples")
    os.makedirs(indiv_dir, exist_ok=True)

    bundles = load_all_needed_bundles(root)
    hdr_cond_cache = {}
    for sub, pid, exr_name, yaw, prompt in HDR_CASES:
        ckey = (exr_name, yaw)
        if ckey not in hdr_cond_cache:
            hdr_cond_cache[ckey] = from_hdr_environment(os.path.join(hdr_dir, exr_name), yaw_deg=yaw, bg_size=768, fov_deg=55.0)

    hdr_results = []
    for idx, (sub, pid, exr_name, yaw, prompt) in enumerate(HDR_CASES):
        b = bundles[pid]
        cond = hdr_cond_cache[(exr_name, yaw)]
        _, _, m1_sh_comp = render_physical_sh_prior_relit(
            b["fg_clean_lin"], b["normals_cam"], b["alpha"], b["shading_in"], cond, use_bokeh_bg=True
        )
        m2_vanilla = load_rgb(os.path.join(raw_dir, f"hdr_{idx:02d}_M2_vanilla_fbc.png"))
        m3_raw = load_rgb(os.path.join(raw_dir, f"hdr_{idx:02d}_M3_guided_fc_raw.png"))
        m3_comp = composite_linear(srgb_to_linear(m3_raw), cond.background_bokeh_srgb, b["alpha"])

        qf = fuse_relighting_quotient_dichromatic(
            fg_clean_lin=b["fg_delit_lin"],
            gen_relit_srgb=m3_raw,
            alpha=b["alpha"],
            target_bg_srgb=cond.background_bokeh_srgb,
            phys_ref_srgb=m1_sh_comp,
            normals_cam=b["normals_cam"],
            dominant_dir=cond.dominant_dir,
        )
        m4_ours = qf.composited_srgb
        tag = f"{pid}__{os.path.splitext(exr_name)[0]}_yaw{int(yaw):+d}"
        save_rgb(os.path.join(indiv_dir, f"{tag}_M4_ours.png"), m4_ours)

        hdr_results.append({
            "subset": sub,
            "pid": pid,
            "scene": f"{os.path.splitext(exr_name)[0]}({int(yaw):+d}d)",
            "input": b["rgb"],
            "M1": m1_sh_comp,
            "M2": m2_vanilla,
            "M3": m3_comp,
            "M4": m4_ours,
            "ratio_vis": qf.ratio_vis_srgb,
            "rim_vis": qf.rim_spec_vis_srgb,
        })

    polar_conds = build_polar_conds()
    polar_results = []
    for subj in ("030", "031", "033"):
        pid = f"POLAR_{subj}_C13_even-light"
        b = bundles[pid]
        for l_key, (gt_code, _, p_cond, _) in polar_conds.items():
            gt_rgb = load_rgb(os.path.join(test_dir, "POLAR", "references", f"POLAR_{subj}_C13_light-{gt_code}.png"))
            _, _, m1_sh = render_physical_sh_prior_relit(
                b["fg_clean_lin"], b["normals_cam"], b["alpha"], b["shading_in"], p_cond, use_bokeh_bg=False
            )
            m2_van = load_rgb(os.path.join(raw_dir, f"polar_{subj}_{l_key}_M2_vanilla_fc.png"))
            m3_raw = load_rgb(os.path.join(raw_dir, f"polar_{subj}_{l_key}_M3_guided_fc_raw.png"))
            m3_guided = composite_linear(srgb_to_linear(m3_raw), p_cond.background_srgb, b["alpha"])
            m4_ours = fuse_relighting_quotient_dichromatic(
                fg_clean_lin=b["fg_delit_lin"],
                gen_relit_srgb=m3_raw,
                alpha=b["alpha"],
                target_bg_srgb=p_cond.background_srgb,
                normals_cam=b["normals_cam"],
                dominant_dir=p_cond.dominant_dir,
                blinn_sheen_weight=0.14,
            ).composited_srgb

            polar_results.append({
                "subject": subj,
                "light": l_key,
                "input": b["rgb"],
                "alpha": b["alpha"],
                "gt": gt_rgb,
                "M1": m1_sh,
                "M2": m2_van,
                "M3": m3_guided,
                "M4": m4_ours,
            })

    rot_b = bundles[ROT_PID]
    rot_frames = []
    for r_idx, yaw in enumerate(ROT_YAWS):
        r_cond = from_hdr_environment(
            os.path.join(hdr_dir, "story_studio_04_2k.exr"), yaw_deg=yaw, bg_size=768, fov_deg=55.0
        )
        _, _, r_m1 = render_physical_sh_prior_relit(
            rot_b["fg_clean_lin"], rot_b["normals_cam"], rot_b["alpha"], rot_b["shading_in"], r_cond, use_bokeh_bg=True
        )
        r_m3_raw = load_rgb(os.path.join(raw_dir, f"rot360_{r_idx:02d}_yaw{int(yaw):03d}_M3_raw.png"))
        r_m4 = fuse_relighting_quotient_dichromatic(
            fg_clean_lin=rot_b["fg_delit_lin"],
            gen_relit_srgb=r_m3_raw,
            alpha=rot_b["alpha"],
            target_bg_srgb=r_cond.background_bokeh_srgb,
            phys_ref_srgb=r_m1,
            normals_cam=rot_b["normals_cam"],
            dominant_dir=r_cond.dominant_dir,
        ).composited_srgb
        rot_frames.append((yaw, r_m4))

    # Quantitative evaluation
    arc_eval = ArcFaceEvaluator(weights_dir=os.path.join(root, "weights", "buffalo_l"))
    perc_eval = PerceptualMetricEvaluator(device="cuda")

    method_keys = ["M1", "M2", "M3", "M4"]
    method_names = {
        "M1": "M1: Physical 3D-SH Baseline",
        "M2": "M2: Vanilla IC-Light (Off-the-shelf)",
        "M3": "M3: 3D-SH Guided IC-Light (No Quotient)",
        "M4": "M4: Ours Full (3D-SH + IC-Light + Guided Quotient)",
    }

    hdr_id_scores = {k: {"ind": [], "canon": []} for k in method_keys}
    for item in hdr_results:
        item["id_scores"] = {}
        for k in method_keys:
            s_ind, s_can = arc_eval.compare_identity(item["input"], item[k])
            hdr_id_scores[k]["ind"].append(s_ind)
            hdr_id_scores[k]["canon"].append(s_can)
            item["id_scores"][k] = (s_ind, s_can)

    rot_id_scores = []
    for yaw, frame in rot_frames:
        s_ind, s_can = arc_eval.compare_identity(rot_b["rgb"], frame)
        rot_id_scores.append({"yaw_deg": int(yaw), "arcface_ind": round(s_ind, 4), "arcface_canon": round(s_can, 4)})

    polar_scores = {k: {"psnr": [], "ssim": [], "lpips": [], "id_canon": []} for k in method_keys}
    for item in polar_results:
        item["aligned_vis"] = {}
        item["metrics"] = {}
        for k in method_keys:
            psnr, ssim, lp, vis_u8 = perc_eval.evaluate_against_gt(item[k], item["gt"], item["alpha"])
            _, s_can = arc_eval.compare_identity(item["input"], item[k])
            polar_scores[k]["psnr"].append(psnr)
            polar_scores[k]["ssim"].append(ssim)
            polar_scores[k]["lpips"].append(lp)
            polar_scores[k]["id_canon"].append(s_can)
            item["aligned_vis"][k] = vis_u8
            item["metrics"][k] = {"psnr": psnr, "ssim": ssim, "lpips": lp, "id_canon": s_can}

    ablation_table = []
    for k in method_keys:
        row = {
            "method_id": k,
            "method_name": method_names[k],
            "indoor_hdr_arcface_ind": round(float(np.mean(hdr_id_scores[k]["ind"])), 4),
            "indoor_hdr_arcface_canon": round(float(np.mean(hdr_id_scores[k]["canon"])), 4),
            "polar_psnr_db": round(float(np.mean(polar_scores[k]["psnr"])), 2),
            "polar_ssim": round(float(np.mean(polar_scores[k]["ssim"])), 4),
            "polar_lpips": round(float(np.mean(polar_scores[k]["lpips"])), 4),
            "polar_arcface_canon": round(float(np.mean(polar_scores[k]["id_canon"])), 4),
        }
        ablation_table.append(row)
        print("  [Summary]", row, flush=True)

    with open(os.path.join(out_dir, "stage3_ablation_metrics.json"), "w", encoding="utf-8") as f:
        json.dump(
            {
                "eval_elapsed_sec": round(time.time() - t0, 2),
                "ablation_summary_table": ablation_table,
                "rotation_360_identity_stability": rot_id_scores,
            },
            f,
            indent=2,
            ensure_ascii=False,
        )

    with open(os.path.join(out_dir, "stage3_ablation_table.csv"), "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(ablation_table[0].keys()))
        writer.writeheader()
        writer.writerows(ablation_table)

    # Render 4 Report-Ready Visual Comparison Figures
    fig1_indices = [0, 1, 2, 6, 7, 9]
    sz = 272
    f1_rows = []
    for idx in fig1_indices:
        it = hdr_results[idx]
        cols = [
            put_label(cv2.resize(it["input"], (sz, sz), interpolation=cv2.INTER_AREA), f"{it['pid']} Input"),
            put_label(cv2.resize(it["M1"], (sz, sz), interpolation=cv2.INTER_AREA), f"M1 3D-SH (ID={it['id_scores']['M1'][0]:.3f})"),
            put_label(cv2.resize(it["M2"], (sz, sz), interpolation=cv2.INTER_AREA), f"M2 Vanilla IC (ID={it['id_scores']['M2'][0]:.3f})"),
            put_label(cv2.resize(it["M3"], (sz, sz), interpolation=cv2.INTER_AREA), f"M3 3DSH+IC (ID={it['id_scores']['M3'][0]:.3f})"),
            put_label(cv2.resize(it["M4"], (sz, sz), interpolation=cv2.INTER_AREA), f"M4 Ours Full (ID={it['id_scores']['M4'][0]:.3f})"),
        ]
        f1_rows.append(np.concatenate(cols, axis=1))
    cv2.imwrite(
        os.path.join(out_dir, "fig1_4method_indoor_hdr_comparison.jpg"),
        cv2.cvtColor(np.concatenate(f1_rows, axis=0), cv2.COLOR_RGB2BGR),
        [cv2.IMWRITE_JPEG_QUALITY, 95],
    )

    f2_indices = [0, 1, 6, 7]
    z_sz = 280
    f2_rows = []
    for idx in f2_indices:
        it = hdr_results[idx]
        kps = arc_eval.detect_5landmarks(it["input"])
        h, w = it["input"].shape[:2]
        cx = int(round(np.mean(kps[:, 0])))
        cy = int(round(np.mean(kps[:, 1])))
        half = int(round(min(h, w) * 0.21))
        x0 = max(0, min(w - 2 * half, cx - half))
        y0 = max(0, min(h - 2 * half, cy - half))
        x1, y1 = x0 + 2 * half, y0 + 2 * half

        def zcrop(im):
            return cv2.resize(im[y0:y1, x0:x1], (z_sz, z_sz), interpolation=cv2.INTER_LINEAR)

        row = np.concatenate([
            put_label(zcrop(it["input"]), f"{it['pid']} Face Zoom (Orig)"),
            put_label(zcrop(it["M2"]), f"M2 Vanilla IC (ID={it['id_scores']['M2'][0]:.3f})"),
            put_label(zcrop(it["M3"]), f"M3 3DSH+IC (ID={it['id_scores']['M3'][0]:.3f})"),
            put_label(zcrop(it["M4"]), f"M4 Ours Quotient (ID={it['id_scores']['M4'][0]:.3f})"),
            put_label(cv2.resize(it["ratio_vis"], (z_sz, z_sz), interpolation=cv2.INTER_AREA), "Guided Ratio Map M(x)"),
            put_label(cv2.resize(it["rim_vis"], (z_sz, z_sz), interpolation=cv2.INTER_AREA), "Rim & Specular Excess"),
        ], axis=1)
        f2_rows.append(row)
    cv2.imwrite(
        os.path.join(out_dir, "fig2_identity_and_pore_zoom_ablation.jpg"),
        cv2.cvtColor(np.concatenate(f2_rows, axis=0), cv2.COLOR_RGB2BGR),
        [cv2.IMWRITE_JPEG_QUALITY, 95],
    )

    p_sz = 250
    f3_rows = []
    for it in polar_results:
        tag = f"POLAR {it['subject']} ({it['light']})"
        row = np.concatenate([
            put_label(cv2.resize(it["input"], (p_sz, p_sz), interpolation=cv2.INTER_AREA), f"{tag} Input"),
            put_label(cv2.resize(it["gt"], (p_sz, p_sz), interpolation=cv2.INTER_AREA), "Real Light-Stage GT"),
            put_label(cv2.resize(it["aligned_vis"]["M1"], (p_sz, p_sz), interpolation=cv2.INTER_AREA), f"M1 3DSH ({it['metrics']['M1']['psnr']:.1f}dB)"),
            put_label(cv2.resize(it["aligned_vis"]["M2"], (p_sz, p_sz), interpolation=cv2.INTER_AREA), f"M2 VanIC ({it['metrics']['M2']['psnr']:.1f}dB)"),
            put_label(cv2.resize(it["aligned_vis"]["M3"], (p_sz, p_sz), interpolation=cv2.INTER_AREA), f"M3 3DSH+IC ({it['metrics']['M3']['psnr']:.1f}dB)"),
            put_label(cv2.resize(it["aligned_vis"]["M4"], (p_sz, p_sz), interpolation=cv2.INTER_AREA), f"M4 Ours ({it['metrics']['M4']['psnr']:.1f}dB)"),
        ], axis=1)
        f3_rows.append(row)
    cv2.imwrite(
        os.path.join(out_dir, "fig3_polar_4method_vs_real_gt.jpg"),
        cv2.cvtColor(np.concatenate(f3_rows, axis=0), cv2.COLOR_RGB2BGR),
        [cv2.IMWRITE_JPEG_QUALITY, 95],
    )

    r_sz = 260
    r_cols = [put_label(cv2.resize(rot_b["rgb"], (r_sz, r_sz), interpolation=cv2.INTER_AREA), f"{ROT_PID} Input")]
    for idx, (yaw, frame) in enumerate(rot_frames):
        sc = rot_id_scores[idx]["arcface_ind"]
        r_cols.append(put_label(cv2.resize(frame, (r_sz, r_sz), interpolation=cv2.INTER_AREA), f"Yaw {int(yaw):03d}d (ID={sc:.3f})"))
    cv2.imwrite(
        os.path.join(out_dir, "fig4_360deg_hdr_rotation_sequence.jpg"),
        cv2.cvtColor(np.concatenate(r_cols, axis=1), cv2.COLOR_RGB2BGR),
        [cv2.IMWRITE_JPEG_QUALITY, 95],
    )

    print("[STAGE 3 ALL COMPLETE] Outputs saved to:", out_dir, flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["generate", "evaluate"], required=True)
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    args = parser.parse_args()

    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    if args.mode == "generate":
        run_generate(root, shard=args.shard, num_shards=args.num_shards)
    else:
        run_evaluate(root)


if __name__ == "__main__":
    main()
