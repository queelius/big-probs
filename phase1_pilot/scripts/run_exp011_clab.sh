#!/usr/bin/env bash
#CLAB gpus=1 cpus=4 ram=16 est=45m priority=normal output=phase1_pilot/runs/exp011
set -euo pipefail

# Preregistered EXP-011 runner: 15 single-query full-sequence NTP pointer arms
# (Wave A: 3-seed DE-008 + B3/B4 delimiter confound; Wave B: d=0 -> d in {0,1} curriculum).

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
  # Fallback: build a fast CUDA venv via uv using persistent UV_CACHE_DIR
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

OUT_DIR="${OUT_DIR:-runs/exp011}"
mkdir -p "$OUT_DIR"

COMMON=(
  scripts/probe_learnability.py
  --tasks pointer
  --kv-format equals
  --queries-per-row 1
  --holdout bindings
  --eval-seed 9004
  --lr 0.001
  --steps 10000
  --device cuda
)

run_arm() {
  local idx="$1"
  local name="$2"
  shift 2
  local out_json="$OUT_DIR/${name}.json"
  echo "=== [${idx}/15] ${name} ($(date -u +%H:%M:%S)) ==="
  "$PY" "${COMMON[@]}" "$@" --output "$out_json"
  echo "::clab::progress ${idx}/15"
}

# --- Wave A: 3-seed DE-008 + B3/B4 delimiter confound + B2 d=0 warm-start ---
run_arm 1  p1_b1_ak_s42   --preset micro-small --variant ntp               --train-depths 0 --ood-depths 1 --query-format ans_key --seed 42
run_arm 2  p1_b1_ak_s137  --preset micro-small --variant ntp               --train-depths 0 --ood-depths 1 --query-format ans_key --seed 137
run_arm 3  p1_b1_ak_s2025 --preset micro-small --variant ntp               --train-depths 0 --ood-depths 1 --query-format ans_key --seed 2025
run_arm 4  p2_b1_ka_s42   --preset micro-small --variant ntp               --train-depths 0 --ood-depths 1 --query-format key_ans --seed 42
run_arm 5  p2_b1_ka_s137  --preset micro-small --variant ntp               --train-depths 0 --ood-depths 1 --query-format key_ans --seed 137
run_arm 6  p2_b1_ka_s2025 --preset micro-small --variant ntp               --train-depths 0 --ood-depths 1 --query-format key_ans --seed 2025
run_arm 7  p3_b3_ka_s42   --preset micro-small --variant pause             --n-pause-tokens 4 --train-depths 0 --ood-depths 1 --query-format key_ans --seed 42
run_arm 8  p3_b3_ak_s42   --preset micro-small --variant pause             --n-pause-tokens 4 --train-depths 0 --ood-depths 1 --query-format ans_key --seed 42
run_arm 9  p4_b4_ka_s42   --preset micro-small --variant continuous_latent --n-latent-steps 4 --train-depths 0 --ood-depths 1 --query-format key_ans --seed 42
run_arm 10 p4_b4_ak_s42   --preset micro-small --variant continuous_latent --n-latent-steps 4 --train-depths 0 --ood-depths 1 --query-format ans_key --seed 42
run_arm 11 p5_b2_ak_s42   --preset micro-large --variant ntp               --train-depths 0 --ood-depths 1 --query-format ans_key --seed 42

# --- Wave B: Curriculum warm-start (d=0 -> d in {0, 1}, OOD d=2, Query: <ans>k) ---
run_arm 12 c1_b1_curr_d01 --preset micro-small --variant ntp               --train-depths 0,1 --ood-depths 2 --query-format ans_key --seed 42 --init-checkpoint "$OUT_DIR/p1_b1_ak_s42.json.d/checkpoint.pt"
run_arm 13 c2_b2_curr_d01 --preset micro-large --variant ntp               --train-depths 0,1 --ood-depths 2 --query-format ans_key --seed 42 --init-checkpoint "$OUT_DIR/p5_b2_ak_s42.json.d/checkpoint.pt"
run_arm 14 c3_b3_curr_d01 --preset micro-small --variant pause             --n-pause-tokens 4 --train-depths 0,1 --ood-depths 2 --query-format ans_key --seed 42 --init-checkpoint "$OUT_DIR/p3_b3_ak_s42.json.d/checkpoint.pt"
run_arm 15 c4_b4_curr_d01 --preset micro-small --variant continuous_latent --n-latent-steps 4 --train-depths 0,1 --ood-depths 2 --query-format ans_key --seed 42 --init-checkpoint "$OUT_DIR/p4_b4_ak_s42.json.d/checkpoint.pt"

# Remove large checkpoints after Wave B completes so pulled outputs stay compact JSONs
rm -rf "$OUT_DIR"/*.json.d
echo "::clab::output phase1_pilot/runs/exp011"
echo "=== EXP-011 ALL 15 ARMS COMPLETE ($(date -u +%H:%M:%S)) ==="
ls -lh "$OUT_DIR"/*.json
