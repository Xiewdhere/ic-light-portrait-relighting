# Source from bash. Keep weights, caches and generated files local to this checkout.
export PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export HF_HOME="$PROJECT_ROOT/cache/hf"
export TORCH_HOME="$PROJECT_ROOT/cache/torch"
export PIP_CACHE_DIR="$PROJECT_ROOT/cache/pip"
export TMPDIR="$PROJECT_ROOT/cache/tmp"
export OPENCV_IO_ENABLE_OPENEXR=1 PYTHONUTF8=1
mkdir -p "$TMPDIR" "$PROJECT_ROOT/outputs"
