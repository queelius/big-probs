#!/usr/bin/env bash
#CLAB gpus=1 cpus=4 ram=32 est=12m priority=normal output=runs/exp025
set -euo pipefail

# Preregistered EXP-025 runner: Calibration-Adaptive Multi-Null Peer Prediction (K=4) across
# BOTH style-confounded and style-balanced 3-family real judge benchmarks (1x A100).

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$REPO_ROOT"
export PYTHONPATH="$REPO_ROOT"
export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

PY="/project/alex_phd/envs/vllm/bin/python"
echo "Using CUDA+HF Python: $PY"
"$PY" -c "import torch, transformers; assert torch.cuda.is_available(); print('torch:', torch.__version__, 'gpu:', torch.cuda.get_device_name(0))"

OUT_DIR="${OUT_DIR:-$REPO_ROOT/runs/exp025}"
mkdir -p "$OUT_DIR"

"$PY" track2_h2/exp025_adaptive_multinull_pp.py \
  --k-null 4 \
  --batch-size 8 \
  --device cuda \
  --output "$OUT_DIR/exp025_adaptive_multinull_pp_summary.json"

echo "::clab::output runs/exp025"
echo "=== EXP-025 DONE ($(date -u +%H:%M:%S)) ==="
ls -lh "$OUT_DIR"
