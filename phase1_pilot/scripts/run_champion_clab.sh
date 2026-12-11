#!/usr/bin/env bash
set -euo pipefail

CHAMPION="${1:?Usage: run_champion_clab.sh <track1_exp049_rl|track2_exp045_phi4_4null|track3_exp046_gsm8k_ccmv> [seed]}"
SEED="${2:-}"

if [[ -d /scratch/siu856591280 ]]; then
  export CACHE_ROOT="/scratch/siu856591280/big_probs_cache"
elif [[ -d /scratch/atowell ]]; then
  export CACHE_ROOT="/scratch/atowell/big_probs_cache"
elif [[ -d /project/alex_phd ]]; then
  export CACHE_ROOT="/project/alex_phd/big_probs_cache"
else
  export CACHE_ROOT="${TMPDIR:-/tmp}/big_probs_cache"
fi
mkdir -p "$CACHE_ROOT"/{hf,uv,uv_python,xdg,tmp,triton,gsm8k,mbpp}
export HF_HOME="$CACHE_ROOT/hf"
unset TRANSFORMERS_CACHE HF_HUB_CACHE || true
export HF_HUB_CACHE="$CACHE_ROOT/hf/hub"
export UV_CACHE_DIR="$CACHE_ROOT/uv"
export UV_PYTHON_INSTALL_DIR="$CACHE_ROOT/uv_python"
export XDG_CACHE_HOME="$CACHE_ROOT/xdg"
export TMPDIR="$CACHE_ROOT/tmp"
export TRITON_CACHE_DIR="$CACHE_ROOT/triton"
export GSM8K_CACHE="$CACHE_ROOT/gsm8k"
export MBPP_CACHE="$CACHE_ROOT/mbpp"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1

if [[ -x /project/alex_phd/envs/vllm/bin/python ]]; then
  PY_CMD=(/project/alex_phd/envs/vllm/bin/python)
else
  PY_CMD=(uv run --no-project --python 3.12 --with torch --with transformers --with accelerate --with numpy --with safetensors --with sentencepiece --with protobuf python)
fi

"${PY_CMD[@]}" -c "import torch; print('torch:', torch.__version__, 'gpu:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu')"

OUT_BASE="phase1_pilot/runs/champions/${CHAMPION}"
mkdir -p "$OUT_BASE"

case "$CHAMPION" in
  track1_exp049_rl)
    S="${SEED:-2047}"
    "${PY_CMD[@]}" phase1_pilot/scripts/exp049_h1_fullft_sft_vs_rl_transfer.py \
      --seed "$S" \
      --only-arm onpolicy_fullft_prepend_rl \
      --save-checkpoint-dir "${OUT_BASE}/model" \
      --output-dir "$OUT_BASE"
    ;;
  track2_exp045_phi4_4null)
    S="${SEED:-2031}"
    "${PY_CMD[@]}" track2_h2/exp045_phi4_primed_and_horizon120_grpo.py \
      --mode horizon120_phi4 \
      --seed "$S" \
      --only-arm phi4_120_test_plus_4null \
      --save-lora-path "${OUT_BASE}/lora_state.pt" \
      --output-dir "$OUT_BASE"
    ;;
  track3_exp046_gsm8k_ccmv)
    S="${SEED:-2046}"
    "${PY_CMD[@]}" track3_h3/exp046_gsm8k_noncode_ccmv.py \
      --seed "$S" \
      --only-ctrl ccmv_capped_m1 \
      --save-lora-path "${OUT_BASE}/lora_state.pt" \
      --output-dir "$OUT_BASE"
    ;;
  *)
    echo "Unknown champion: $CHAMPION" >&2
    exit 2
    ;;
esac

echo "=== CHAMPION ${CHAMPION} DONE ($(date +%H:%M:%S)) ==="
ls -lh "$OUT_BASE"
