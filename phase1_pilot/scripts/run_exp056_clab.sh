#!/usr/bin/env bash
set -euo pipefail

if [[ -d /scratch/siu856591280 ]]; then
  export CACHE_ROOT="/scratch/siu856591280/big_probs_cache"
elif [[ -d /scratch/atowell ]]; then
  export CACHE_ROOT="/scratch/atowell/big_probs_cache"
elif [[ -d /project/alex_phd ]]; then
  export CACHE_ROOT="/project/alex_phd/big_probs_cache"
else
  export CACHE_ROOT="${TMPDIR:-/tmp}/big_probs_cache"
fi
mkdir -p "$CACHE_ROOT"/{hf,uv,uv_python,xdg,tmp,triton,gsm8k}
export HF_HOME="$CACHE_ROOT/hf"
export UV_CACHE_DIR="$CACHE_ROOT/uv"
export UV_PYTHON_INSTALL_DIR="$CACHE_ROOT/uv_python"
export XDG_CACHE_HOME="$CACHE_ROOT/xdg"
export TMPDIR="$CACHE_ROOT/tmp"
export TRITON_CACHE_DIR="$CACHE_ROOT/triton"
export GSM8K_CACHE="$CACHE_ROOT/gsm8k"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1

# Both Ouro-1.4B/2.6B (transformers 4.55) and Huginn-0125 (transformers 4.44) require transformers 4.x.
# Reuse preinstalled torch/CUDA from vllm env when present and overlay only transformers 4.55.4 + hf-hub/tokenizers (~25 MB) into scratch.
if [[ -x /project/alex_phd/envs/vllm/bin/python ]]; then
  TF4_DIR="$CACHE_ROOT/tf455_overlay"
  if [[ ! -d "$TF4_DIR/transformers" ]]; then
    uv pip install --python /project/alex_phd/envs/vllm/bin/python \
      --target "$TF4_DIR" --no-deps --cache-dir "$CACHE_ROOT/uv" \
      "transformers==4.55.4" "huggingface-hub==0.34.4" "tokenizers==0.21.4"
  fi
  export PYTHONPATH="$TF4_DIR:${PYTHONPATH:-}"
  PY_CMD=(/project/alex_phd/envs/vllm/bin/python)
else
  PY_CMD=(uv run --no-project --python 3.12 --with torch --with 'transformers==4.55.4' --with 'huggingface-hub==0.34.4' --with 'tokenizers==0.21.4' --with accelerate --with numpy --with safetensors --with sentencepiece --with protobuf python)
fi

"${PY_CMD[@]}" -c "import torch; print('torch:', torch.__version__, 'gpu:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu')"
"${PY_CMD[@]}" phase1_pilot/scripts/exp056_looped_counterfactual_and_echo_probe.py \
  --output-dir phase1_pilot/runs/exp056

echo "=== EXP-056 DONE ($(date +%H:%M:%S)) ==="
ls -lh phase1_pilot/runs/exp056/
