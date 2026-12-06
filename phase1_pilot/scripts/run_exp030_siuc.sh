#!/usr/bin/env bash
set -euo pipefail

# SIUC has a 10 GB hard $HOME quota: route ALL caches strictly to /scratch/siu856591280 on SIUC.
# On SIUE (an21), keep default HF_HOME so cached models are reused with zero re-downloads.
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
  PY_CMD=(uv run --no-project --python 3.12 --with torch --with transformers --with accelerate --with numpy --with safetensors --with sentencepiece --with protobuf python)
fi

"${PY_CMD[@]}" -c "import torch; print('torch:', torch.__version__, 'gpu:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu', 'vram_gb:', round(torch.cuda.get_device_properties(0).total_memory/1e9,1) if torch.cuda.is_available() else 0)"

"${PY_CMD[@]}" phase1_pilot/scripts/exp030_untruncated_twostage_and_exact_twins.py \
  --n-twostage 240 \
  --writer-steps 120 \
  --writer-max-toks 160 \
  --stage2-max-new 64 \
  --n-twins-cal 80 \
  --n-twins-test 100 \
  --output-dir phase1_pilot/runs/exp030

echo "=== EXP-030 DONE ($(date +%H:%M:%S)) ==="
ls -lh phase1_pilot/runs/exp030/
