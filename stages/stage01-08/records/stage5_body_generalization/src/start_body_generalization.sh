#!/usr/bin/env bash
# Run from project, only on a currently unoccupied GPU. Never install packages here.
set -eo pipefail
cd "$(dirname "$0")/.."
source env.sh
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 WANDB_MODE=disabled
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
used=$(nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader)
id=$(nvidia-smi --query-gpu=uuid,memory.used,utilization.gpu --format=csv,noheader,nounits | awk -F', ' -v busy="$used" '$2<16 && $3==0 && !index(busy,$1) && !found {print $1;found=1}')
if [[ -z "$id" ]]; then echo NO_IDLE_GPU; exit 3; fi
export CUDA_VISIBLE_DEVICES="$id"
nvidia-smi -i "$id" --query-gpu=index,uuid,memory.used,utilization.gpu --format=csv,noheader
log="outputs/stage5_body_$(TZ=Asia/Shanghai date +%m%d_%H%M%S).log"
echo "$log"
test ! -e "$log"
timeout 2000 venv/bin/python -I -u src/run_body_generalization.py --data data/body_generalization 2>&1 | tee "$log"
