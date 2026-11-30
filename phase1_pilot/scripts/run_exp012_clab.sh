#!/usr/bin/env bash
#CLAB gpus=1 cpus=4 ram=16 est=45m priority=normal output=phase1_pilot/runs/exp012
set -euo pipefail

# Preregistered EXP-012 runner (9 arms):
#   Part A (7 arms): Huginn-style Looped Transformer vs. NTP & fair-warm-start B4 on pointer chains.
#   Part B (2 arms): Ephemeral prepended background context (`prepend`) vs. inline thought (`inline`)
#                    starting from a 100%-competent `d=0` `B1` checkpoint (zero-shot OOD + 1000 RL steps).

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PILOT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$PILOT_DIR"
export PYTHONPATH="$PILOT_DIR"
export PYTHONUNBUFFERED=1

pick_cuda_python() {
  for cand in \
    "${CUDA_PYTHON:-}" \
    "$(command -v python3 || true)" \
    "$(command -v python || true)" \
    /project/alex_phd/envs/rlm/bin/python \
    /project/alex_phd/envs/vllm/bin/python \
    "$HOME/venv/bin/python"
  do
    [ -n "$cand" ] && [ -x "$cand" ] || continue
    if "$cand" -c "import torch, numpy; assert torch.cuda.is_available()" >/dev/null 2>&1; then
      echo "$cand"
      return 0
    fi
  done
  if command -v uv >/dev/null 2>&1; then
    local venv_dir="${CLAB_CHECKPOINT_DIR:-/tmp}/big_probs_cuda_venv"
    if [ ! -x "$venv_dir/bin/python" ]; then
      uv venv "$venv_dir" >&2
      uv pip install --python "$venv_dir/bin/python" numpy torch --index-url https://download.pytorch.org/whl/cu124 >&2
    fi
    if "$venv_dir/bin/python" -c "import torch, numpy; assert torch.cuda.is_available()" >/dev/null 2>&1; then
      echo "$venv_dir/bin/python"
      return 0
    fi
  fi
  return 1
}

PY="$(pick_cuda_python)" || { echo "ERROR: no CUDA-enabled Python with torch+numpy found" >&2; exit 1; }
echo "Using CUDA Python: $PY"
"$PY" -c "import torch; print('torch:', torch.__version__, 'gpu:', torch.cuda.get_device_name(0))"

OUT_DIR="${OUT_DIR:-runs/exp012}"
mkdir -p "$OUT_DIR"

COMMON_PROBE=(
  scripts/probe_learnability.py
  --tasks pointer
  --kv-format equals
  --queries-per-row 1
  --holdout bindings
  --eval-seed 9005
  --lr 0.001
  --steps 10000
  --device cuda
)

run_probe_arm() {
  local idx="$1"
  local name="$2"
  shift 2
  local out_json="$OUT_DIR/${name}.json"
  echo "=== [${idx}/9] ${name} ($(date -u +%H:%M:%S)) ==="
  "$PY" "${COMMON_PROBE[@]}" "$@" --output "$out_json"
  echo "::clab::progress ${idx}/9"
}

# --- Part A Wave 1: d=0 baselines (B1 anchor + 2-seed Looped + Looped DE-008 test) ---
run_probe_arm 1 l0_b1_d0       --preset micro-small --variant ntp    --train-depths 0 --ood-depths 1 --query-format ans_key --seed 42
run_probe_arm 2 l1_loop_d0_s42 --preset micro-small --variant looped --n-loops 3 --eval-loops 1,3,5 --train-depths 0 --ood-depths 1 --query-format ans_key --seed 42
run_probe_arm 3 l1_loop_d0_s137 --preset micro-small --variant looped --n-loops 3 --eval-loops 1,3,5 --train-depths 0 --ood-depths 1 --query-format ans_key --seed 137
run_probe_arm 4 l2_loop_d0_ka  --preset micro-small --variant looped --n-loops 3 --eval-loops 1,3,5 --train-depths 0 --ood-depths 1 --query-format key_ans --seed 42

# Preregistered warm-start selector: prefer seed 42 if d=0 acc >= 0.80, else pick higher of s42/s137
LOOP_CKPT="$("$PY" -c "
import json
a = json.load(open('$OUT_DIR/l1_loop_d0_s42.json'))['cells']['eval_id|pointer_chain|d0']['acc']
b = json.load(open('$OUT_DIR/l1_loop_d0_s137.json'))['cells']['eval_id|pointer_chain|d0']['acc']
print('$OUT_DIR/l1_loop_d0_s42.json.d/checkpoint.pt' if (a >= 0.80 or a >= b) else '$OUT_DIR/l1_loop_d0_s137.json.d/checkpoint.pt')
")"
echo "Selected Looped d=0 warm-start checkpoint: $LOOP_CKPT"

# --- Part A Wave 2: 2-hop wall (Looped curriculum + Looped scratch + fair B4 warm-start from B1) ---
run_probe_arm 5 l3_loop_curr_d01   --preset micro-small --variant looped --n-loops 3 --eval-loops 3,4,5,6 --train-depths 0,1 --ood-depths 2 --query-format ans_key --seed 42 --init-checkpoint "$LOOP_CKPT"
run_probe_arm 6 l4_loop_d1_scratch --preset micro-small --variant looped --n-loops 3 --eval-loops 3,4,5,6 --train-depths 1 --ood-depths 0,2 --query-format ans_key --seed 42
run_probe_arm 7 l5_b4_from_b1_d01  --preset micro-small --variant continuous_latent --n-latent-steps 4 --train-depths 0,1 --ood-depths 2 --query-format ans_key --seed 42 --init-checkpoint "$OUT_DIR/l0_b1_d0.json.d/checkpoint.pt"

# --- Part B: Ephemeral Prepended Background Context vs. Inline Thought (from 100%-competent B1) ---
COMMON_RL=(
  scripts/exp012_thought_placement.py
  --preset micro-small
  --init-checkpoint "$OUT_DIR/l0_b1_d0.json.d/checkpoint.pt"
  --thought-len 4
  --group-size 4
  --rl-steps 1000
  --batch-size 32
  --lr 0.0003
  --lambda-ntp 0.2
  --continuation-sft-weight 0.5
  --train-depths 0,1
  --ood-depths 2
  --kv-format equals
  --query-format ans_key
  --seed 42
  --eval-seed 9005
  --device cuda
)

echo "=== [8/9] t1_inline_rl ($(date -u +%H:%M:%S)) ==="
"$PY" "${COMMON_RL[@]}" --thought-position inline --output "$OUT_DIR/t1_inline_rl.json"
echo "::clab::progress 8/9"

echo "=== [9/9] t2_prepend_rl ($(date -u +%H:%M:%S)) ==="
"$PY" "${COMMON_RL[@]}" --thought-position prepend --output "$OUT_DIR/t2_prepend_rl.json"
echo "::clab::progress 9/9"

# Clean checkpoints so pulled output artifact stays compact JSONs
rm -rf "$OUT_DIR"/*.json.d
echo "::clab::output phase1_pilot/runs/exp012"
echo "=== EXP-012 ALL 9 ARMS COMPLETE ($(date -u +%H:%M:%S)) ==="
ls -lh "$OUT_DIR"/*.json
