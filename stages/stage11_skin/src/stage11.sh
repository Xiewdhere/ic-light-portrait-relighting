#!/usr/bin/env bash
set -eo pipefail
cd "$(dirname "$0")/.."
source env.sh
set -u
export USE_TF=0 USE_FLAX=0 WANDB_MODE=disabled HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1
export TF_CPP_MIN_LOG_LEVEL=3 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=2
mode=${1:?choose prepare/test/batch/reuse/custom/evaluate/gallery};shift
if [[ $mode == custom ]]; then
    dest=$1;shift
    [[ ! -e $dest ]] || { printf 'Choose an unused directory\n';exit 2; }
    bash src/stage9.sh custom "$dest" "$@"
    mode=reuse;set -- "$dest/baseline" "$dest/comparison" "$dest/highlight" --delight "${DELIGHT:-0.60}"
fi
export CUDA_VISIBLE_DEVICES=''
case "$mode" in
    prepare)
        used=$(nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader)
        id=$(nvidia-smi --query-gpu=uuid,memory.used,utilization.gpu --format=csv,noheader,nounits | awk -F', ' -v busy="$used" '$2<16 && $3==0 && !index(busy,$1) && !found {print $1;found=1}')
        if [[ -z "$id" ]];then printf 'NO_IDLE_GPU\n';exit 3;fi
        export CUDA_VISIBLE_DEVICES="$id"
        nvidia-smi -i "$id" --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader
        file=src/stage11_prepare.py;;
    test|evaluate|gallery) file="src/stage11_${mode}.py";;
    batch|reuse) file=src/stage11.py;set -- "$mode" "$@";;
    *) printf 'Unknown mode\n';exit 2;;
esac
exec timeout 1800 venv/bin/python -IBu "$file" "$@"
