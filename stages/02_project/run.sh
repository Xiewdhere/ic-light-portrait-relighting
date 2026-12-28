#!/usr/bin/env bash
# Keep caller-relative photo and output paths, even when launched outside the project.
set -euo pipefail
base="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
if [[ -n "${RELIGHT_PYTHON:-}" ]]; then py=$RELIGHT_PYTHON
elif [[ -x "$base/.venv/bin/python" ]]; then py="$base/.venv/bin/python"
elif [[ -x "$base/venv/bin/python" ]]; then py="$base/venv/bin/python"
elif [[ -f "$base/../../delivery/01_final_v1/lock.json" && -x "$base/../../venv/bin/python" ]]; then py="$base/../../venv/bin/python"
else py=python3; fi
exec "$py" -IB "$base/run.py" "$@"
