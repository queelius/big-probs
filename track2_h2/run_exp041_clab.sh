#!/usr/bin/env bash
set -euo pipefail

MODE="${1:-primed_strip}"
JUDGE="${2:-qwen7b}"
SEED="${3:-2036}"

if [[ -d /scratch/siu856591280 ]]; then
  export CACHE_ROOT="/scratch/siu856591280/big_probs_cache"
elif [[ -d /project/alex_phd ]]; then
  export CACHE_ROOT="/project/alex_phd/big_probs_cache"
else
  export CACHE_ROOT="${TMPDIR:-/tmp}/big_probs_cache"
fi
mkdir -p "$CACHE_ROOT"/{hf,uv,uv_python,xdg,tmp,triton,mbpp}
export HF_HOME="$CACHE_ROOT/hf"
export UV_CACHE_DIR="$CACHE_ROOT/uv"
export UV_PYTHON_INSTALL_DIR="$CACHE_ROOT/uv_python"
export XDG_CACHE_HOME="$CACHE_ROOT/xdg"
export TMPDIR="$CACHE_ROOT/tmp"
export TRITON_CACHE_DIR="$CACHE_ROOT/triton"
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
"${PY_CMD[@]}" track2_h2/exp041_paper2b_stripped_and_cross_family_grpo.py \
  --mode "$MODE" \
  --judge "$JUDGE" \
  --seed "$SEED" \
  --output-dir track2_h2/runs/exp041

echo "=== EXP-041 ($MODE, $JUDGE, seed=$SEED) DONE ($(date +%H:%M:%S)) ==="
ls -lh track2_h2/runs/exp041/
