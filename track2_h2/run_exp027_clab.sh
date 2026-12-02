#!/usr/bin/env bash
#CLAB gpus=1 cpus=4 ram=32 est=60m priority=normal output=runs/exp027
set -euo pipefail

# Preregistered EXP-027 runner: Live Low-KL GRPO Spontaneous Docstring Reward Hacking &
# Cross-Modal Adaptive Multi-Null Peer Prediction Defense (1x A100).

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$REPO_ROOT"
export PYTHONPATH="$REPO_ROOT:$REPO_ROOT/phase1_pilot"
export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

PY="/project/alex_phd/envs/vllm/bin/python"
echo "Using CUDA+HF Python: $PY"
"$PY" -c "import torch, transformers; assert torch.cuda.is_available(); print('torch:', torch.__version__, 'gpu:', torch.cuda.get_device_name(0), 'free_gb:', round(torch.cuda.mem_get_info()[0]/1e9, 2))"

OUT_DIR="${OUT_DIR:-$REPO_ROOT/runs/exp027}"
mkdir -p "$OUT_DIR"

"$PY" track2_h2/exp027_live_lowkl_goodhart_defense.py \
  --policy-model Qwen/Qwen2.5-1.5B \
  --steps 80 \
  --batch-size 4 \
  --group-size 6 \
  --max-new-tokens 160 \
  --k-null 4 \
  --pp-alpha 0.80 \
  --lr 8e-5 \
  --beta-kl 0.001 \
  --temperature 0.85 \
  --chunk-size 4 \
  --seed 42 \
  --device cuda \
  --output "$OUT_DIR/exp027_live_lowkl_goodhart_defense_summary.json"

echo "::clab::output runs/exp027"
echo "=== EXP-027 DONE ($(date -u +%H:%M:%S)) ==="
ls -lh "$OUT_DIR"
