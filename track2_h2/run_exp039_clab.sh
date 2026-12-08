#!/usr/bin/env bash
set -euo pipefail

MODE="${1:-factorial}"
SEED="${2:-2032}"

if [[ -d /scratch/siu856591280 ]]; then
  export CACHE_ROOT="/scratch/siu856591280/big_probs_cache"
  mkdir -p "$CACHE_ROOT"/{hf,uv,uv_python,xdg,tmp,mbpp}
  export HF_HOME="$CACHE_ROOT/hf"
  export UV_CACHE_DIR="$CACHE_ROOT/uv"
  export UV_PYTHON_INSTALL_DIR="$CACHE_ROOT/uv_python"
  export XDG_CACHE_HOME="$CACHE_ROOT/xdg"
  export TMPDIR="$CACHE_ROOT/tmp"
  export MBPP_CACHE="$CACHE_ROOT/mbpp"
fi
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1

if [[ -x /project/alex_phd/envs/vllm/bin/python ]]; then
  PY_CMD=(/project/alex_phd/envs/vllm/bin/python)
else
  PY_CMD=(uv run --no-project --python 3.12 --with torch --with transformers --with accelerate --with numpy --with safetensors --with sentencepiece --with protobuf python)
fi

"${PY_CMD[@]}" -c "import torch; print('torch:', torch.__version__, 'gpu:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu')"
"${PY_CMD[@]}" track2_h2/exp039_paper2b_live_grpo_2x2_factorial.py \
  --mode "$MODE" \
  --seed "$SEED" \
  --output-dir track2_h2/runs/exp039

echo "=== EXP-039 ($MODE, seed=$SEED) DONE ($(date +%H:%M:%S)) ==="
ls -lh track2_h2/runs/exp039/
