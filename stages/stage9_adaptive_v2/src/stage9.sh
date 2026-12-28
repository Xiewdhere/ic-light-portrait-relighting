#!/usr/bin/env bash
set -eo pipefail
cd "$(dirname "$0")/.."
source env.sh
set -u
export USE_TF=0 USE_FLAX=0 WANDB_MODE=disabled HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=2 TF_CPP_MIN_LOG_LEVEL=3 TF_NUM_INTRAOP_THREADS=2 TF_NUM_INTEROP_THREADS=1
export CUDA_VISIBLE_DEVICES=''
if [ $# -lt 1 ]; then printf 'Modes: test, prepare, batch, evaluate, gallery, custom, reuse\n'; exit 2; fi
mode=$1; shift
case "$mode" in
  test|prepare|batch|custom|reuse)
    if [[ ${S9_CPU:-0} != 1 ]]; then
      used=$(nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader)
      id=$(nvidia-smi --query-gpu=uuid,memory.used,utilization.gpu --format=csv,noheader,nounits | awk -F', ' -v busy="$used" '$2<16 && $3==0 && !index(busy,$1) && !found {print $1;found=1}')
      if [[ -z "$id" ]]; then printf 'NO_IDLE_GPU\n'; exit 3; fi
      export CUDA_VISIBLE_DEVICES="$id"
      nvidia-smi -i "$id" --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader
    fi;;
  evaluate|gallery) ;;
  *) printf 'Unknown mode: %s\n' "$mode";exit 2;;
esac
case "$mode" in
  custom)
    dest=$1; shift
    if [[ -e $dest ]]; then printf 'Choose a new directory for --dest\n';exit 2;fi
    for arg in "$@"; do [[ $arg != --dest* ]] || exit 2; done
    mkdir -p cache/stage6 cache/stage7
    timeout 1800 venv/bin/python -IBu src/stage7_custom.py "$@" --dest "$dest/baseline"
    set -- "$dest/baseline" "$dest/comparison"; mode=reuse;;
esac
case "$mode" in
  gallery|evaluate|test) file="src/stage9_${mode}.py";;
  *) file=src/stage9.py; set -- "$mode" "$@";;
esac
exec timeout 2400 venv/bin/python -IBu "$file" "$@"
