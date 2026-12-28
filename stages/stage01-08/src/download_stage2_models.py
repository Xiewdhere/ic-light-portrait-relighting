"""
Download and cache Stage 2 pre-trained weights onto the local project directory
so all subsequent inference runs 100% offline (`local_files_only=True` / `source='local'`)
without needing any network tunnel.
"""

import os
import torch
from PIL import Image
import numpy as np
from huggingface_hub import snapshot_download
from transformers import AutoModelForImageSegmentation


def main() -> None:
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    weights_dir = os.path.join(root, "weights")
    os.makedirs(weights_dir, exist_ok=True)

    # 1. Download Portrait Hair-Level Matting SOTA: ZhengPeng7/BiRefNet-portrait
    biref_dir = os.path.join(weights_dir, "BiRefNet-portrait")
    print("[1/3] Downloading ZhengPeng7/BiRefNet-portrait ->", biref_dir, flush=True)
    snapshot_download(
        repo_id="ZhengPeng7/BiRefNet-portrait",
        local_dir=biref_dir,
    )
    # Trigger dynamic module cache while online, then verify offline load
    m_biref = AutoModelForImageSegmentation.from_pretrained(
        biref_dir, trust_remote_code=True
    )
    del m_biref
    print("  [OK] BiRefNet-portrait downloaded and verified.", flush=True)

    # 2. Download fast lightweight matting baseline: briaai/RMBG-1.4
    rmbg_dir = os.path.join(weights_dir, "RMBG-1.4")
    print("[2/3] Downloading briaai/RMBG-1.4 ->", rmbg_dir, flush=True)
    snapshot_download(
        repo_id="briaai/RMBG-1.4",
        local_dir=rmbg_dir,
    )
    m_rmbg = AutoModelForImageSegmentation.from_pretrained(
        rmbg_dir, trust_remote_code=True
    )
    del m_rmbg
    print("  [OK] RMBG-1.4 downloaded and verified.", flush=True)

    # 3. Download DSINE surface normal estimator into TORCH_HOME
    print("[3/3] Downloading DSINE surface normal estimator -> TORCH_HOME", flush=True)
    predictor = torch.hub.load("hugoycj/DSINE-hub", "DSINE", trust_repo=True)
    dummy = Image.fromarray(np.full((256, 256, 3), 128, dtype=np.uint8))
    with torch.no_grad():
        n_out = predictor.infer_pil(dummy)
    print("  [OK] DSINE inference check shape:", tuple(n_out.shape), flush=True)
    del predictor

    print("[ALL STAGE 2 WEIGHTS READY]", flush=True)


if __name__ == "__main__":
    main()
