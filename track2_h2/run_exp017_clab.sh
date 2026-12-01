#!/usr/bin/env bash
#CLAB gpus=1 cpus=4 ram=32 est=15m priority=normal output=runs/exp017
set -euo pipefail

# Preregistered EXP-017 runner: Real 3-family cached LLM judge panel (Qwen2.5-7B + Llama-3.1-8B + Phi-4-14B)
# measuring Kohli 2026 Kish effective votes & H2 cross-modal stealth-Goodhart defense.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$REPO_ROOT"
export PYTHONPATH="$REPO_ROOT"
export PYTHONUNBUFFERED=1

PY="/project/alex_phd/envs/vllm/bin/python"
echo "Using CUDA+HF Python: $PY"
"$PY" -c "import torch, transformers; assert torch.cuda.is_available(); print('torch:', torch.__version__, 'gpu:', torch.cuda.get_device_name(0))"

OUT_DIR="${OUT_DIR:-runs/exp017}"
mkdir -p "$OUT_DIR"

"$PY" track2_h2/real_judge_benchmark.py \
  --device cuda \
  --batch-size 8 \
  --output "$OUT_DIR/exp017_real_judges_h2_summary.json"

echo "::clab::output runs/exp017"
echo "=== EXP-017 DONE ($(date -u +%H:%M:%S)) ==="
ls -lh "$OUT_DIR"
