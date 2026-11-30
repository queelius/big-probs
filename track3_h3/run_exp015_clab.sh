#!/usr/bin/env bash
#CLAB gpus=0 cpus=4 ram=8 est=5m priority=normal output=runs/exp015
set -euo pipefail

# Preregistered EXP-015 runner: Track 3 H3 Causal Replay + Co-Adaptive Sim + CCMV Auto-Decay (CPU-only).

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

OUT_DIR="${OUT_DIR:-runs/exp015}"
mkdir -p "$OUT_DIR"

"$PY" track3_h3/run_exp015.py \
  --seeds 101,202,303,404,505 \
  --deltas 0.0,0.5,1.0,1.5,2.0 \
  --budgets 0,25,75,200,500 \
  --output "$OUT_DIR/exp015_h3_causal_replay_summary.json"

echo "::clab::output runs/exp015"
echo "=== EXP-015 DONE ($(date -u +%H:%M:%S)) ==="
ls -lh "$OUT_DIR"
