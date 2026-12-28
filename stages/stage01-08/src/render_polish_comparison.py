"""
Render Before-vs-After Polish Close-Up Comparison Figure (`fig5_polish_before_vs_after_closeup.jpg`)
Directly compares `outputs/stage3_v1_backup` vs `outputs/stage3_final_ablation` across the
exact artifacts identified after Stage 3 v1:
  1. POLAR 031 ear darkroom LED bulb protrusion -> cleanly stripped without touching warm ear skin.
  2. FFHQ_00432 lower-right hair fringe against blown-out window -> reddish-brown halo eliminated.
  3. FFHQ_00432 bleached right-cheek glare relit into dark studio -> warm melanin skin tone restored.
  4. Tightened M3 prior guidance (0.58/0.26) + Two-Band Quotient & 3D Blinn-Phong skin micro-sheen.
"""

import os
import cv2
import numpy as np


def add_header(img_rgb: np.ndarray, text: str, bar_h: int = 34, scale: float = 0.54) -> np.ndarray:
    """Attach a clean dark header bar above `img_rgb` so titles never overlap existing labels."""
    w = img_rgb.shape[1]
    bar = np.full((bar_h, w, 3), 26, dtype=np.uint8)
    cv2.putText(bar, text, (10, 23), cv2.FONT_HERSHEY_SIMPLEX, scale, (245, 245, 245), 1, cv2.LINE_AA)
    return np.concatenate([bar, img_rgb], axis=0)


def load_rgb(path: str) -> np.ndarray:
    im = cv2.imread(path, cv2.IMREAD_COLOR)
    if im is None:
        raise FileNotFoundError(f"Missing image: {path}")
    return cv2.cvtColor(im, cv2.COLOR_BGR2RGB)


def crop_resize(img: np.ndarray, x0: float, y0: float, x1: float, y1: float, sz: int) -> np.ndarray:
    h, w = img.shape[:2]
    xa, xb = int(round(x0 * w)), int(round(x1 * w))
    ya, yb = int(round(y0 * h)), int(round(y1 * h))
    return cv2.resize(img[ya:yb, xa:xb], (sz, sz), interpolation=cv2.INTER_NEAREST)


def main() -> None:
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    v1_dir = os.path.join(root, "outputs", "stage3_v1_backup")
    v2_dir = os.path.join(root, "outputs", "stage3_final_ablation")
    test_dir = os.path.join(root, "data", "portrait-relighting-test")
    sz = 280

    # 1. POLAR 031 ear studio bulb removal (Row 3 of fig3_polar_4method_vs_real_gt.jpg: y in [2*250:3*250])
    f3_v1 = load_rgb(os.path.join(v1_dir, "fig3_polar_4method_vs_real_gt.jpg"))
    f3_v2 = load_rgb(os.path.join(v2_dir, "fig3_polar_4method_vs_real_gt.jpg"))
    p031_in = load_rgb(os.path.join(test_dir, "POLAR", "inputs", "POLAR_031_C13_even-light.png"))
    # Column 6 (index 5) of fig3 is M4 Ours, row index 2 is POLAR 031 left_-36 (each cell 250x250)
    p031_v1_m4 = f3_v1[2 * 250 : 3 * 250, 5 * 250 : 6 * 250]
    p031_v2_m4 = f3_v2[2 * 250 : 3 * 250, 5 * 250 : 6 * 250]

    row1 = np.concatenate([
        add_header(cv2.resize(p031_in, (sz, sz), interpolation=cv2.INTER_AREA), "POLAR 031 Input (Ear Bulb)"),
        add_header(cv2.resize(p031_v1_m4, (sz, sz), interpolation=cv2.INTER_LINEAR), "Before Polish (v1 M4)"),
        add_header(crop_resize(p031_v1_m4, 0.56, 0.30, 0.88, 0.62, sz), "Zoom Before: Bulb Artifact"),
        add_header(cv2.resize(p031_v2_m4, (sz, sz), interpolation=cv2.INTER_LINEAR), "After Polish (v2 M4)"),
        add_header(crop_resize(p031_v2_m4, 0.56, 0.30, 0.88, 0.62, sz), "Zoom After: Clean Ear Edge"),
    ], axis=1)

    # 2. FFHQ_00432 x studio_small_01_2k: bleached cheek chromaticity + lower-right hair fringe
    ff_in = load_rgb(os.path.join(test_dir, "FFHQ", "FFHQ_00432.png"))
    ff_v1 = load_rgb(os.path.join(v1_dir, "samples", "FFHQ_00432__studio_small_01_2k_yaw+0_M4_ours.png"))
    ff_v2 = load_rgb(os.path.join(v2_dir, "samples", "FFHQ_00432__studio_small_01_2k_yaw+0_M4_ours.png"))

    row2 = np.concatenate([
        add_header(cv2.resize(ff_in, (sz, sz), interpolation=cv2.INTER_AREA), "FFHQ_00432 (Glare Input)"),
        add_header(cv2.resize(ff_v1, (sz, sz), interpolation=cv2.INTER_AREA), "Before: Ashy Skin & Fringe"),
        add_header(crop_resize(ff_v1, 0.68, 0.64, 0.98, 0.94, sz), "Hair Zoom Before (Red Halo)"),
        add_header(cv2.resize(ff_v2, (sz, sz), interpolation=cv2.INTER_AREA), "After: Warm Skin & Clean Hair"),
        add_header(crop_resize(ff_v2, 0.68, 0.64, 0.98, 0.94, sz), "Hair Zoom After (Clean)"),
    ], axis=1)

    # 3. Tightened M3 prior guidance (Row 2 CFD_BM_022_NT of fig1, cell=272)
    f1_v1 = load_rgb(os.path.join(v1_dir, "fig1_4method_indoor_hdr_comparison.jpg"))
    f1_v2 = load_rgb(os.path.join(v2_dir, "fig1_4method_indoor_hdr_comparison.jpg"))
    bm_in = load_rgb(os.path.join(test_dir, "CFD", "CFD_BM_022_NT.jpg"))
    bm_v1_m3 = f1_v1[1 * 272 : 2 * 272, 3 * 272 : 4 * 272]
    bm_v2_m3 = f1_v2[1 * 272 : 2 * 272, 3 * 272 : 4 * 272]
    bm_v1_m4 = f1_v1[1 * 272 : 2 * 272, 4 * 272 : 5 * 272]
    bm_v2_m4 = f1_v2[1 * 272 : 2 * 272, 4 * 272 : 5 * 272]

    row3 = np.concatenate([
        add_header(cv2.resize(bm_in, (sz, sz), interpolation=cv2.INTER_AREA), "CFD_BM_022_NT Input"),
        add_header(cv2.resize(bm_v1_m3, (sz, sz), interpolation=cv2.INTER_LINEAR), "M3 Before (denoise=0.72)"),
        add_header(cv2.resize(bm_v2_m3, (sz, sz), interpolation=cv2.INTER_LINEAR), "M3 After (denoise=0.58)"),
        add_header(cv2.resize(bm_v1_m4, (sz, sz), interpolation=cv2.INTER_LINEAR), "M4 Before Polish"),
        add_header(cv2.resize(bm_v2_m4, (sz, sz), interpolation=cv2.INTER_LINEAR), "M4 After (2-Band + Sheen)"),
    ], axis=1)

    sheet = np.concatenate([row1, row2, row3], axis=0)
    out_p = os.path.join(v2_dir, "fig5_polish_before_vs_after_closeup.jpg")
    cv2.imwrite(out_p, cv2.cvtColor(sheet, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 95])
    print("[Polish Comparison Saved] ->", out_p, flush=True)


if __name__ == "__main__":
    main()
