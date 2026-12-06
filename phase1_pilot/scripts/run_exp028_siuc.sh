#!/usr/bin/env bash
#CLAB gpus=1 vram=70 cpus=8 ram=48 est=55m priority=normal output=phase1_pilot/runs/exp028
set -euo pipefail

# Preregistered EXP-028 runner (SIUC A100 80GB safe: ALL caches under /scratch/siu856591280!).

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PILOT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
REPO_ROOT="$(cd "$PILOT_DIR/.." && pwd)"
cd "$PILOT_DIR"
export PYTHONPATH="$REPO_ROOT:$PILOT_DIR"
export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

# Respect SIUC 10GB $HOME quota!
if [ -d "/scratch/siu856591280" ]; then
  SCR="/scratch/siu856591280/big_probs_cache"
  mkdir -p "$SCR/hf" "$SCR/uv" "$SCR/uv_py" "$SCR/xdg" "$SCR/tmp" "$SCR/gsm8k"
  export HF_HOME="$SCR/hf"
  export UV_CACHE_DIR="$SCR/uv"
  export UV_PYTHON_INSTALL_DIR="$SCR/uv_py"
  export XDG_CACHE_HOME="$SCR/xdg"
  export TMPDIR="$SCR/tmp"
  GSM_CACHE="$SCR/gsm8k"
else
  GSM_CACHE="/tmp/big_probs_gsm8k_cache"
fi

OUT_DIR="${OUT_DIR:-$PILOT_DIR/runs/exp028}"
mkdir -p "$OUT_DIR"

# Prefer prebuilt CUDA venv if present (SIUE), else clean uv run --no-project (SIUC)
if [ -x "/project/alex_phd/envs/vllm/bin/python" ]; then
  RUN_PY=(/project/alex_phd/envs/vllm/bin/python)
else
  export PATH="$HOME/.local/bin:$PATH"
  RUN_PY=(uv run --no-project --python 3.12 --with torch --with transformers --with accelerate --with numpy --with safetensors --with sentencepiece --with protobuf python)
fi

"${RUN_PY[@]}" -c "import torch, transformers; assert torch.cuda.is_available(); print('torch:', torch.__version__, 'gpu:', torch.cuda.get_device_name(0), 'vram_gb:', round(torch.cuda.mem_get_info()[1]/1e9, 1))"

"${RUN_PY[@]}" scripts/exp028_unleakable_twostage_and_singlepass_router.py \
  --base-model Qwen/Qwen2.5-1.5B \
  --ceiling-3b Qwen/Qwen2.5-3B \
  --n-twostage 300 \
  --n-gsm-eval 200 \
  --thought-len 96 \
  --group-size 8 \
  --rl-steps 120 \
  --batch-size 4 \
  --chunk-size 4 \
  --lora-rank 16 \
  --lora-alpha 32.0 \
  --lr 5e-5 \
  --beta-kl-thought 0.04 \
  --lambda-ntp 0.2 \
  --continuation-sft-weight 0.2 \
  --temperature 0.8 \
  --seed 42 \
  --cache-dir "$GSM_CACHE" \
  --device cuda \
  --output "$OUT_DIR/exp028_unleakable_twostage_and_singlepass_router_summary.json"

echo "::clab::output phase1_pilot/runs/exp028"
echo "=== EXP-028 DONE ($(date -u +%H:%M:%S)) ==="
ls -lh "$OUT_DIR"
