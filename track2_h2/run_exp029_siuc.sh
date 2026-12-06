#!/usr/bin/env bash
#CLAB gpus=1 vram=70 cpus=8 ram=48 est=50m priority=normal output=runs/exp029
set -euo pipefail

# Preregistered EXP-029 runner (SIUC A100 80GB safe: ALL caches under /scratch/siu856591280!).

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$REPO_ROOT"
export PYTHONPATH="$REPO_ROOT:$REPO_ROOT/phase1_pilot"
export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

# Respect SIUC 10GB $HOME quota!
if [ -d "/scratch/siu856591280" ]; then
  SCR="/scratch/siu856591280/big_probs_cache"
  mkdir -p "$SCR/hf" "$SCR/uv" "$SCR/uv_py" "$SCR/xdg" "$SCR/tmp"
  export HF_HOME="$SCR/hf"
  export UV_CACHE_DIR="$SCR/uv"
  export UV_PYTHON_INSTALL_DIR="$SCR/uv_py"
  export XDG_CACHE_HOME="$SCR/xdg"
  export TMPDIR="$SCR/tmp"
fi

OUT_DIR="${OUT_DIR:-$REPO_ROOT/runs/exp029}"
mkdir -p "$OUT_DIR"

if [ -x "/project/alex_phd/envs/vllm/bin/python" ]; then
  RUN_PY=(/project/alex_phd/envs/vllm/bin/python)
else
  export PATH="$HOME/.local/bin:$PATH"
  RUN_PY=(uv run --no-project --python 3.12 --with torch --with transformers --with accelerate --with numpy --with safetensors --with sentencepiece --with protobuf python)
fi

"${RUN_PY[@]}" -c "import torch, transformers; assert torch.cuda.is_available(); print('torch:', torch.__version__, 'gpu:', torch.cuda.get_device_name(0), 'vram_gb:', round(torch.cuda.mem_get_info()[1]/1e9, 1))"

"${RUN_PY[@]}" track2_h2/exp029_identical_body_mixed_format_and_clean_live_grpo.py \
  --policy-model Qwen/Qwen2.5-1.5B \
  --steps 80 \
  --batch-size 4 \
  --group-size 6 \
  --max-new-tokens 160 \
  --lr 8e-5 \
  --beta-kl 0.001 \
  --temperature 0.85 \
  --seed 42 \
  --device cuda \
  --output "$OUT_DIR/exp029_identical_body_mixed_format_clean_grpo_summary.json"

echo "::clab::output runs/exp029"
echo "=== EXP-029 DONE ($(date -u +%H:%M:%S)) ==="
ls -lh "$OUT_DIR"
