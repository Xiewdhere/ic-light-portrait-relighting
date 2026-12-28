#!/usr/bin/env bash
set -eo pipefail
cd "$(dirname "$0")/.."
source env.sh
set -u
export USE_TF=0 USE_FLAX=0 WANDB_MODE=disabled HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=2 TF_CPP_MIN_LOG_LEVEL=3 TF_NUM_INTRAOP_THREADS=2 TF_NUM_INTEROP_THREADS=1
mode=$1; shift
if [[ $mode == custom ]]; then
    dest=$1; shift
    [[ ! -e $dest ]] || { printf 'Choose a fresh destination\n'; exit 2; }
    bash src/stage9.sh custom "$dest" "$@"
    mode=reuse;set -- "$dest/baseline" "$dest/comparison" "$dest/delight"
fi
export CUDA_VISIBLE_DEVICES=''
case "$mode" in
 batch|reuse) file=src/stage10.py;set -- "$mode" "$@";;
 evaluate|test|gallery) file="src/stage10_${mode}.py";;
 *) printf 'custom / reuse / batch / evaluate / test / gallery\n'; exit 2;;
esac
exec timeout 1800 venv/bin/python -IBu "$file" "$@"
