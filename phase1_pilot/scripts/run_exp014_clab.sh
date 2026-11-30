#!/usr/bin/env bash
#CLAB gpus=1 cpus=4 ram=24 est=35m priority=normal output=phase1_pilot/runs/exp014
set -euo pipefail

# Preregistered EXP-014 runner: Pretrained Qwen/Qwen2.5-0.5B 2x2 factorial
# ({inline, prepend} x {think_tags, natural_notes}) zero-shot + 200 live SSL-as-RL steps.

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

OUT_DIR="${OUT_DIR:-runs/exp014}"
mkdir -p "$OUT_DIR"

"$PY" scripts/exp014_qwen_prepend_rl.py \
  --model-id Qwen/Qwen2.5-0.5B \
  --thought-len 20 \
  --group-size 4 \
  --rl-steps 200 \
  --batch-size 8 \
  --eval-batch-size 16 \
  --n-eval 120 \
  --n-train-per-task 800 \
  --lr 1e-5 \
  --lambda-ntp 0.2 \
  --continuation-sft-weight 0.2 \
  --temperature 0.8 \
  --seed 42 \
  --eval-seed 9014 \
  --device cuda \
  --output "$OUT_DIR/exp014_qwen_prepend_summary.json"

echo "::clab::output phase1_pilot/runs/exp014"
echo "=== EXP-014 DONE ($(date -u +%H:%M:%S)) ==="
ls -lh "$OUT_DIR"
