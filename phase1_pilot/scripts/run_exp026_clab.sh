#!/usr/bin/env bash
#CLAB gpus=1 cpus=4 ram=32 est=55m priority=normal output=phase1_pilot/runs/exp026
set -euo pipefail

# Preregistered EXP-026 runner: Self-Supervised Value-of-Thinking (VoT) Metacognitive Routing
# from Zero-Label T2-self Rewards + Small-Thinker (1.5B RL) / Big-Reader (3B, 7B, Llama-8B) Co-Processor.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PILOT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
REPO_ROOT="$(cd "$PILOT_DIR/.." && pwd)"
cd "$PILOT_DIR"
export PYTHONPATH="$REPO_ROOT:$PILOT_DIR"
export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

PY="/project/alex_phd/envs/vllm/bin/python"
echo "Using CUDA+HF Python: $PY"
"$PY" -c "import torch, transformers; assert torch.cuda.is_available(); print('torch:', torch.__version__, 'gpu:', torch.cuda.get_device_name(0), 'free_gb:', round(torch.cuda.mem_get_info()[0]/1e9, 2))"

OUT_DIR="${OUT_DIR:-$PILOT_DIR/runs/exp026}"
mkdir -p "$OUT_DIR"

"$PY" scripts/exp026_vot_routing_and_coprocessor.py \
  --base-model Qwen/Qwen2.5-1.5B \
  --ceiling-3b Qwen/Qwen2.5-3B \
  --thought-len 96 \
  --group-size 8 \
  --rl-steps 120 \
  --batch-size 4 \
  --chunk-size 4 \
  --eval-batch-size 8 \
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
  --output "$OUT_DIR/exp026_vot_routing_and_coprocessor_summary.json"

echo "::clab::output phase1_pilot/runs/exp026"
echo "=== EXP-026 DONE ($(date -u +%H:%M:%S)) ==="
ls -lh "$OUT_DIR"
