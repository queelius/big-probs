#!/usr/bin/env bash
#CLAB gpus=1 cpus=4 ram=24 est=40m priority=normal output=phase1_pilot/runs/exp018
set -euo pipefail

# Preregistered EXP-018 runner: Qwen/Qwen2.5-1.5B (vs 3B dense ceiling) GSM8K Prepend vs RLP Inline
# with G=8 rollouts, L=96 thought length, pure-PyTorch LoRA (r=16, alpha=32), and Schulman K3 thought-KL.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PILOT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
REPO_ROOT="$(cd "$PILOT_DIR/.." && pwd)"
cd "$PILOT_DIR"
export PYTHONPATH="$REPO_ROOT:$PILOT_DIR"
export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

PY="/project/alex_phd/envs/vllm/bin/python"
echo "Using CUDA+HF Python: $PY"
"$PY" -c "import torch, transformers; assert torch.cuda.is_available(); print('torch:', torch.__version__, 'transformers:', transformers.__version__, 'gpu:', torch.cuda.get_device_name(0), 'free_gb:', round(torch.cuda.mem_get_info()[0]/1e9, 2))"

OUT_DIR="${OUT_DIR:-$PILOT_DIR/runs/exp018}"
mkdir -p "$OUT_DIR"

"$PY" scripts/exp018_gsm8k_15b_kl_prepend.py \
  --base-model Qwen/Qwen2.5-1.5B \
  --ceiling-3b Qwen/Qwen2.5-3B \
  --thought-len 96 \
  --group-size 8 \
  --rl-steps 120 \
  --batch-size 4 \
  --chunk-size 4 \
  --eval-batch-size 8 \
  --n-train 4000 \
  --n-eval 200 \
  --lora-rank 16 \
  --lora-alpha 32.0 \
  --lr 5e-5 \
  --beta-kl-thought 0.04 \
  --lambda-ntp 0.2 \
  --continuation-sft-weight 0.2 \
  --temperature 0.8 \
  --seed 42 \
  --device cuda \
  --output "$OUT_DIR/exp018_gsm8k_15b_kl_prepend_summary.json"

echo "::clab::output phase1_pilot/runs/exp018"
echo "=== EXP-018 DONE ($(date -u +%H:%M:%S)) ==="
ls -lh "$OUT_DIR"
