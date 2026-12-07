#!/usr/bin/env bash
set -euo pipefail

if [[ -d /scratch/siu856591280 ]]; then
  export CACHE_ROOT="/scratch/siu856591280/big_probs_cache"
  mkdir -p "$CACHE_ROOT"/{hf,uv,uv_python,xdg,tmp,gsm}
  export HF_HOME="$CACHE_ROOT/hf"
  export UV_CACHE_DIR="$CACHE_ROOT/uv"
  export UV_PYTHON_INSTALL_DIR="$CACHE_ROOT/uv_python"
  export XDG_CACHE_HOME="$CACHE_ROOT/xdg"
  export TMPDIR="$CACHE_ROOT/tmp"
  export GSM_CACHE="$CACHE_ROOT/gsm"
fi
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1

if [[ -x /project/alex_phd/envs/vllm/bin/python ]]; then
  PY_CMD=(/project/alex_phd/envs/vllm/bin/python)
else
  PY_CMD=(uv run --no-project --python 3.13 --with torch --with transformers --with accelerate --with numpy --with safetensors --with sentencepiece --with protobuf python)
fi

"${PY_CMD[@]}" -c "import torch; print('torch:', torch.__version__, 'gpu:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu')"
"${PY_CMD[@]}" phase1_pilot/scripts/exp037_causal_induction_head_ablation.py \
  --n-gsm8k 100 \
  --ks 4,8,16,32 \
  --n-rand-seeds 3 \
  --seed 2037 \
  --output-dir phase1_pilot/runs/exp037

echo "=== EXP-037 DONE ($(date +%H:%M:%S)) ==="
ls -lh phase1_pilot/runs/exp037/
