"""
Stage 1 Verification Runner:
1. Verifies numerical S^2 orthonormality of the 9 Real Spherical Harmonics basis functions.
2. Processes all 6 Poly Haven 2K OpenEXR indoor panoramas across multiple rotation yaw angles,
   exporting camera-aligned ACES tone-mapped backgrounds (with linear-HDR optical bokeh),
   3x9 RGB Spherical Harmonics coefficients (.npz), and diffuse light-probe sphere previews.
3. Generates calibrated POLAR directional single-light SH conditions (azimuth -36 deg & +36 deg,
   elevation 0 deg) and places the rendered analytical SH diffuse spheres right next to real
   POLAR Light-Stage Ground-Truth photos (`light-000083` & `light-000088`) to verify exact
   geometric coordinate & lighting-direction alignment!
"""

import glob
import json
import os
import cv2
import numpy as np

from lighting_adapter import (
    from_directional_light,
    from_hdr_environment,
    from_ldr_background,
    linear_to_srgb,
    load_hdr_rgb,
    render_diffuse_sphere_preview,
    tonemap_aces,
    verify_sh_orthonormality,
)


def put_label(img_rgb: np.ndarray, text: str, xy=(12, 28), scale=0.65) -> np.ndarray:
    out = img_rgb.copy()
    cv2.putText(out, text, (xy[0] + 1, xy[1] + 1), cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(out, text, xy, cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), 1, cv2.LINE_AA)
    return out


def main() -> None:
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    hdr_dir = os.path.join(project_root, "data", "portrait-relighting-indoor-hdr")
    polar_dir = os.path.join(project_root, "data", "portrait-relighting-test", "POLAR")
    out_dir = os.path.join(project_root, "outputs", "stage1_lighting_preview")
    os.makedirs(out_dir, exist_ok=True)

    # 1. Orthonormality self-check
    ortho_err = verify_sh_orthonormality(height=256, width=512)
    print(f"[Self-Check] Max S^2 SH orthonormality error: {ortho_err:.2e}")
    assert ortho_err < 1e-3, f"SH basis orthonormality check failed: {ortho_err}"

    # 2. Process all 6 indoor EXR panoramas + build overview sheet & 4-angle rotation demo
    exr_paths = sorted(glob.glob(os.path.join(hdr_dir, "*.exr")))
    assert len(exr_paths) == 6, f"Expected 6 EXR files, found {len(exr_paths)}"

    rows = []
    meta_records = {}

    for exr_path in exr_paths:
        stem = os.path.splitext(os.path.basename(exr_path))[0]
        hdr_raw = load_hdr_rgb(exr_path)
        pano_med = float(np.median(0.2126 * hdr_raw[..., 0] + 0.7152 * hdr_raw[..., 1] + 0.0722 * hdr_raw[..., 2]))
        pano_thumb = linear_to_srgb(tonemap_aces(cv2.resize(hdr_raw, (512, 256), interpolation=cv2.INTER_AREA), exposure=0.25 / max(pano_med, 1e-4)))
        pano_thumb = put_label(pano_thumb, f"{stem} (Equirect EXR)")

        # Default yaw = 0 deg condition + save .npz & bokeh background
        cond0 = from_hdr_environment(exr_path, yaw_deg=0.0, bg_size=768, fov_deg=55.0)
        cv2.imwrite(
            os.path.join(out_dir, f"{stem}_bg_bokeh_yaw0.png"),
            cv2.cvtColor(cond0.background_bokeh_srgb, cv2.COLOR_RGB2BGR),
        )
        np.savez(
            os.path.join(out_dir, f"{stem}_sh_yaw0.npz"),
            radiance_sh=cond0.radiance_sh,
            irradiance_sh=cond0.irradiance_sh,
            dominant_dir=cond0.dominant_dir,
        )

        bg_thumb = cv2.resize(cond0.background_bokeh_srgb, (256, 256), interpolation=cv2.INTER_AREA)
        bg_thumb = put_label(bg_thumb, "Camera BG (Bokeh+ACES)")

        # Render diffuse light-probe spheres across 4 yaw rotations (0, +90, +180, -90 deg)
        spheres = []
        for yaw in (0.0, 90.0, 180.0, -90.0):
            c_yaw = cond0 if yaw == 0.0 else from_hdr_environment(exr_path, yaw_deg=yaw, bg_size=256, fov_deg=55.0)
            sp = render_diffuse_sphere_preview(c_yaw.irradiance_sh, size=256, bg_value=36)
            sp = put_label(sp, f"SH Sphere yaw={int(yaw):+d}d")
            spheres.append(sp)

        # Also verify Mode 3 (LDR background -> SH estimation) on the tone-mapped BG
        cond_ldr = from_ldr_background(cond0.background_srgb, out_size=256, name=f"{stem}_ldr")

        row = np.concatenate([pano_thumb, bg_thumb] + spheres, axis=1)  # height 256, width 512 + 5*256 = 1792
        rows.append(row)
        meta_records[stem] = {
            "dominant_dir_yaw0": [round(float(v), 4) for v in cond0.dominant_dir],
            "exposure_scale": round(cond0.exposure_scale, 4),
            "ldr_est_dominant_dir": [round(float(v), 4) for v in cond_ldr.dominant_dir],
        }
        print(f"  [HDR OK] {stem}: dom_dir={meta_records[stem]['dominant_dir_yaw0']}, exp={cond0.exposure_scale:.3f}")

    hdr_sheet = np.concatenate(rows, axis=0)
    hdr_sheet_path = os.path.join(out_dir, "overview_6hdr_backgrounds_and_sh_spheres.jpg")
    cv2.imwrite(hdr_sheet_path, cv2.cvtColor(hdr_sheet, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 94])

    # 3. Verify calibrated directional SH alignment against real POLAR Light-Stage references (+-36 deg)
    cond_left = from_directional_light(elevation_deg=0.0, azimuth_deg=-36.0, name="POLAR_light_000083_left36")
    cond_right = from_directional_light(elevation_deg=0.0, azimuth_deg=+36.0, name="POLAR_light_000088_right36")
    np.savez(
        os.path.join(out_dir, "polar_calibrated_directional_sh.npz"),
        left36_irradiance_sh=cond_left.irradiance_sh,
        right36_irradiance_sh=cond_right.irradiance_sh,
        left36_dir=cond_left.dominant_dir,
        right36_dir=cond_right.dominant_dir,
    )

    sp_left = put_label(render_diffuse_sphere_preview(cond_left.irradiance_sh, size=320, bg_value=24), "SH Sphere (-36 deg Left)")
    sp_right = put_label(render_diffuse_sphere_preview(cond_right.irradiance_sh, size=320, bg_value=24), "SH Sphere (+36 deg Right)")

    in_p = cv2.cvtColor(cv2.imread(os.path.join(polar_dir, "inputs", "POLAR_030_C13_even-light.png")), cv2.COLOR_BGR2RGB)
    gt_l = cv2.cvtColor(cv2.imread(os.path.join(polar_dir, "references", "POLAR_030_C13_light-000083.png")), cv2.COLOR_BGR2RGB)
    gt_r = cv2.cvtColor(cv2.imread(os.path.join(polar_dir, "references", "POLAR_030_C13_light-000088.png")), cv2.COLOR_BGR2RGB)

    in_thumb = put_label(cv2.resize(in_p, (320, 320), interpolation=cv2.INTER_AREA), "POLAR 030 Even-Light Input")
    gt_l_thumb = put_label(cv2.resize(gt_l, (320, 320), interpolation=cv2.INTER_AREA), "POLAR GT 000083 (-36d Left)")
    gt_r_thumb = put_label(cv2.resize(gt_r, (320, 320), interpolation=cv2.INTER_AREA), "POLAR GT 000088 (+36d Right)")

    polar_row = np.concatenate([in_thumb, gt_l_thumb, sp_left, gt_r_thumb, sp_right], axis=1)
    polar_sheet_path = os.path.join(out_dir, "verify_polar_directional_sh_alignment.jpg")
    cv2.imwrite(polar_sheet_path, cv2.cvtColor(polar_row, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 95])

    with open(os.path.join(out_dir, "stage1_lighting_summary.json"), "w", encoding="utf-8") as f:
        json.dump(
            {
                "sh_orthonormality_max_error": ortho_err,
                "hdr_scenes": meta_records,
                "polar_left36_dir": [round(float(v), 4) for v in cond_left.dominant_dir],
                "polar_right36_dir": [round(float(v), 4) for v in cond_right.dominant_dir],
            },
            f,
            indent=2,
            ensure_ascii=False,
        )
    print("[Stage 1 Complete] Saved previews to:", out_dir)


if __name__ == "__main__":
    main()
