#!/usr/bin/env bash
#CLAB gpus=1 cpus=4 ram=32 est=20m priority=normal output=phase1_pilot/runs/exp024
set -euo pipefail

# Preregistered EXP-024 runner: 4-Family Cross-Architecture Placement Law & Induction-Head Echo Probe
# (Qwen2.5-1.5B, SmolLM2-1.7B, Meta-Llama-3.1-8B-Instruct, microsoft/phi-4 on 1x A100).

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

OUT_DIR="${OUT_DIR:-$PILOT_DIR/runs/exp024}"
mkdir -p "$OUT_DIR"

"$PY" scripts/exp024_cross_arch_placement_and_echo.py \
  --n-gsm8k 100 \
  --n-ptr 80 \
  --thought-len 96 \
  --device cuda \
  --output "$OUT_DIR/exp024_cross_arch_placement_summary.json"

echo "::clab::output phase1_pilot/runs/exp024"
echo "=== EXP-024 DONE ($(date -u +%H:%M:%S)) ==="
ls -lh "$OUT_DIR"
