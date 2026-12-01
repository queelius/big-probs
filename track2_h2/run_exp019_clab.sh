#!/usr/bin/env bash
#CLAB gpus=1 cpus=4 ram=32 est=10m priority=normal output=runs/exp019
set -euo pipefail

# Preregistered EXP-019 runner: Breakdown-robust (median) & calibration-gated cross-modal H2 defense
# on real 3-family cached LLM judges (Qwen2.5-7B + Llama-3.1-8B + Phi-4-14B), fixing DE-013 & regret CUSUM.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$REPO_ROOT"
export PYTHONPATH="$REPO_ROOT"
export PYTHONUNBUFFERED=1

PY="/project/alex_phd/envs/vllm/bin/python"
echo "Using CUDA+HF Python: $PY"
"$PY" -c "import torch, transformers; assert torch.cuda.is_available(); print('torch:', torch.__version__, 'gpu:', torch.cuda.get_device_name(0))"

OUT_DIR="${OUT_DIR:-runs/exp019}"
mkdir -p "$OUT_DIR"

"$PY" track2_h2/exp019_calibrated_real_judges.py \
  --device cuda \
  --batch-size 8 \
  --output "$OUT_DIR/exp019_calibrated_real_judges_summary.json"

echo "::clab::output runs/exp019"
echo "=== EXP-019 DONE ($(date -u +%H:%M:%S)) ==="
ls -lh "$OUT_DIR"
