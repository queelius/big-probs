#!/usr/bin/env bash
#CLAB gpus=1 cpus=4 ram=24 est=40m priority=normal output=phase1_pilot/runs/exp016
set -euo pipefail

# Preregistered EXP-016 runner: Real GSM8K 2x2 factorial ({inline, prepend} x {R2_log, R3_brier})
# on Qwen/Qwen2.5-0.5B benchmarked against Qwen/Qwen2.5-1.5B and Qwen/Qwen2.5-3B dense ceilings.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PILOT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$PILOT_DIR"
export PYTHONPATH="$PILOT_DIR"
export PYTHONUNBUFFERED=1

pick_cuda_hf_python() {
  for cand in \
    "${CUDA_PYTHON:-}" \
    /project/alex_phd/envs/vllm/bin/python \
    "$(command -v python3 || true)" \
    "$(command -v python || true)"
  do
    [ -n "$cand" ] && [ -x "$cand" ] || continue
    if "$cand" -c "import torch, transformers; assert torch.cuda.is_available()" >/dev/null 2>&1; then
      echo "$cand"
      return 0
    fi
  done
  return 1
}

PY="$(pick_cuda_hf_python)" || { echo "ERROR: no CUDA Python with torch+transformers found" >&2; exit 1; }
echo "Using CUDA+HF Python: $PY"
"$PY" -c "import torch, transformers; print('torch:', torch.__version__, 'transformers:', transformers.__version__, 'gpu:', torch.cuda.get_device_name(0))"

OUT_DIR="${OUT_DIR:-runs/exp016}"
mkdir -p "$OUT_DIR"

"$PY" scripts/exp016_gsm8k_prepend_vs_rlp.py \
  --base-model Qwen/Qwen2.5-0.5B \
  --ceiling-15b Qwen/Qwen2.5-1.5B \
  --ceiling-3b Qwen/Qwen2.5-3B \
  --thought-len 64 \
  --group-size 4 \
  --rl-steps 150 \
  --batch-size 8 \
  --chunk-size 8 \
  --eval-batch-size 16 \
  --n-train 4000 \
  --n-eval 200 \
  --lr 1e-5 \
  --lambda-ntp 0.2 \
  --continuation-sft-weight 0.2 \
  --temperature 0.8 \
  --seed 42 \
  --cache-dir "${CLAB_CHECKPOINT_DIR:-/tmp}/gsm8k_cache" \
  --device cuda \
  --output "$OUT_DIR/exp016_gsm8k_prepend_vs_rlp_summary.json"

echo "::clab::output phase1_pilot/runs/exp016"
echo "=== EXP-016 DONE ($(date -u +%H:%M:%S)) ==="
ls -lh "$OUT_DIR"
