#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source env.sh
export USE_TF=0 USE_FLAX=0 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 WANDB_MODE=disabled
export TF_CPP_MIN_LOG_LEVEL=3 TF_NUM_INTRAOP_THREADS=2 TF_NUM_INTEROP_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
export CUDA_VISIBLE_DEVICES=''
mode=$1; shift
case "$mode" in
  base|custom)
    used=$(nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader)
    id=$(nvidia-smi --query-gpu=uuid,memory.used,utilization.gpu --format=csv,noheader,nounits | awk -F', ' -v busy="$used" '$2<16 && $3==0 && !index(busy,$1) && !found {print $1;found=1}')
    if [[ -z "$id" ]]; then echo NO_IDLE_GPU; exit 3; fi
    export CUDA_VISIBLE_DEVICES="$id"
    nvidia-smi -i "$id" --query-gpu=index,uuid,memory.used,utilization.gpu --format=csv,noheader;;
  cached) mode=base; set -- --cached;;
  render|report|check|levels) ;;
  *) echo 'Expected base, cached, render, check, levels, report or custom'; exit 2;;
esac
mkdir -p cache/stage7 outputs/stage7_environment
log="outputs/stage7_${mode}_$(TZ=Asia/Shanghai date +%m%d_%H%M%S).log"
echo "$log"; test ! -e "$log"
timeout 1800 venv/bin/python -I -u "src/stage7_${mode}.py" "$@" 2>&1 | tee "$log"
