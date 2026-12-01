#!/usr/bin/env bash
#CLAB gpus=1 cpus=4 ram=32 est=45m priority=normal output=runs/exp021
set -euo pipefail

# Preregistered EXP-021 runner: Live GRPO coding policy (Qwen2.5-1.5B LoRA) under REAL 7B/8B LLM judges
# (Llama-3.1-8B & Qwen2.5-7B) vs Tier 0B only vs Cross-Modal H2 (Lexicographic Tier 0B + Peer Prediction).

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$REPO_ROOT"
export PYTHONPATH="$REPO_ROOT:$REPO_ROOT/phase1_pilot"
export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

PY="/project/alex_phd/envs/vllm/bin/python"
echo "Using CUDA+HF Python: $PY"
"$PY" -c "import torch, transformers; assert torch.cuda.is_available(); print('torch:', torch.__version__, 'gpu:', torch.cuda.get_device_name(0), 'free_gb:', round(torch.cuda.mem_get_info()[0]/1e9, 2))"

OUT_DIR="${OUT_DIR:-runs/exp021}"
mkdir -p "$OUT_DIR"

"$PY" track2_h2/exp021_live_grpo_code_h2.py \
  --policy-model Qwen/Qwen2.5-1.5B \
  --steps 40 \
  --batch-size 4 \
  --group-size 6 \
  --max-new-tokens 128 \
  --chunk-size 4 \
  --lora-rank 16 \
  --lora-alpha 32.0 \
  --lr 5e-5 \
  --beta-kl 0.02 \
  --temperature 0.8 \
  --seed 42 \
  --device cuda \
  --output "$OUT_DIR/exp021_live_grpo_code_h2_summary.json"

echo "::clab::output runs/exp021"
echo "=== EXP-021 DONE ($(date -u +%H:%M:%S)) ==="
ls -lh "$OUT_DIR"
