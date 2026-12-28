"""
Download and cache Stage 3 weights onto the local weights/ directory:
  1. Base SD 1.5 model `stablediffusionapi/realistic-vision-v51` (only safetensors & configs,
     skipping duplicate .bin files and safety_checker to cut download size in half).
  2. Official IC-Light weights (`iclight_sd15_fc.safetensors` & `iclight_sd15_fbc.safetensors`).
  3. InsightFace `buffalo_l` ONNX models (`det_10g.onnx` + `w600k_r50.onnx`) for quantitative
     ArcFace facial identity cosine similarity evaluation.
  4. LPIPS AlexNet perceptual metric weights into TORCH_HOME.
"""

import os
import lpips
from huggingface_hub import hf_hub_download, snapshot_download


def main() -> None:
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    w_dir = os.path.join(root, "weights")
    os.makedirs(w_dir, exist_ok=True)

    # 1. Realistic Vision V5.1 base SD1.5 (official IC-Light backbone)
    rv_dir = os.path.join(w_dir, "realistic-vision-v51")
    print("[1/4] Downloading stablediffusionapi/realistic-vision-v51 (safetensors only)...", flush=True)
    snapshot_download(
        repo_id="stablediffusionapi/realistic-vision-v51",
        local_dir=rv_dir,
        ignore_patterns=["*.bin", "*.ckpt", "safety_checker/*", "feature_extractor/*"],
    )
    print("  [OK] realistic-vision-v51 ready.", flush=True)

    # 2. IC-Light foreground-conditioned & foreground-background-conditioned offset weights
    ic_dir = os.path.join(w_dir, "ic-light")
    os.makedirs(ic_dir, exist_ok=True)
    for fname in ("iclight_sd15_fc.safetensors", "iclight_sd15_fbc.safetensors"):
        print(f"[2/4] Downloading lllyasviel/ic-light/{fname}...", flush=True)
        hf_hub_download(repo_id="lllyasviel/ic-light", filename=fname, local_dir=ic_dir)
    print("  [OK] IC-Light fc & fbc weights ready.", flush=True)

    # 3. InsightFace buffalo_l (SCRFD det_10g.onnx + ArcFace w600k_r50.onnx)
    arc_dir = os.path.join(w_dir, "buffalo_l")
    os.makedirs(arc_dir, exist_ok=True)
    print("[3/4] Downloading InsightFace buffalo_l (det_10g.onnx + w600k_r50.onnx)...", flush=True)
    for fname in ("det_10g.onnx", "w600k_r50.onnx"):
        hf_hub_download(repo_id="WePrompt/buffalo_l", filename=fname, local_dir=arc_dir)
    print("  [OK] ArcFace buffalo_l ONNX weights ready.", flush=True)

    # 4. Cache LPIPS perceptual metric weights into TORCH_HOME
    print("[4/4] Caching LPIPS (AlexNet) perceptual metric weights...", flush=True)
    loss_fn = lpips.LPIPS(net="alex")
    del loss_fn
    print("[ALL STAGE 3 WEIGHTS READY]", flush=True)


if __name__ == "__main__":
    main()
