#!/usr/bin/env bash
#CLAB gpus=0 cpus=8 ram=8 est=10m priority=normal output=runs/exp013
set -euo pipefail

# Preregistered EXP-013 runner: Track 2 H2 Cross-Modal Stealth-Goodhart Benchmark (CPU-only).

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$REPO_ROOT"
export PYTHONPATH="$REPO_ROOT"
export PYTHONUNBUFFERED=1

pick_numpy_python() {
  for cand in \
    "${PYTHON_BIN:-}" \
    "$(command -v python3 || true)" \
    "$(command -v python || true)" \
    /project/alex_phd/envs/vllm/bin/python \
    "$HOME/venv/bin/python"
  do
    [ -n "$cand" ] && [ -x "$cand" ] || continue
    if "$cand" -c "import numpy" >/dev/null 2>&1; then
      echo "$cand"
      return 0
    fi
  done
  return 1
}

PY="$(pick_numpy_python)" || { echo "ERROR: no Python with numpy found" >&2; exit 1; }
echo "Using Python: $PY"
"$PY" -c "import numpy; print('numpy:', numpy.__version__)"

OUT_DIR="${OUT_DIR:-runs/exp013}"
mkdir -p "$OUT_DIR"

"$PY" track2_h2/run_exp013.py \
  --seeds 101,202,303,404,505 \
  --rhos 0.0,0.4,0.7,0.9 \
  --kl-betas 0.05,0.12,0.25,0.50,1.00 \
  --default-kl-beta 0.25 \
  --kl-sweep-rho 0.8 \
  --steps 300 \
  --workers 8 \
  --output "$OUT_DIR/exp013_h2_stealth_goodhart_summary.json" \
  --raw-output "$OUT_DIR/exp013_raw_trajectories.json"

echo "::clab::output runs/exp013"
echo "=== EXP-013 DONE ($(date -u +%H:%M:%S)) ==="
ls -lh "$OUT_DIR"
