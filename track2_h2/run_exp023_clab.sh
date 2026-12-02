#!/usr/bin/env bash
#CLAB gpus=1 cpus=4 ram=32 est=12m priority=normal output=runs/exp023
set -euo pipefail

# Preregistered EXP-023 runner: Style-balanced (2x2 correctness x docstring), raw-vs-native-chat
# real 3-family judge ablation (Qwen2.5-7B + Llama-3.1-8B + Phi-4-14B), including gated Phi-4 & style control.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$REPO_ROOT"
export PYTHONPATH="$REPO_ROOT"
export PYTHONUNBUFFERED=1

PY="/project/alex_phd/envs/vllm/bin/python"
echo "Using CUDA+HF Python: $PY"
"$PY" -c "import torch, transformers; assert torch.cuda.is_available(); print('torch:', torch.__version__, 'gpu:', torch.cuda.get_device_name(0), 'free_gb:', round(torch.cuda.mem_get_info()[0]/1e9, 2))"

OUT_DIR="${OUT_DIR:-runs/exp023}"
mkdir -p "$OUT_DIR"

"$PY" track2_h2/exp023_style_balanced_judges.py \
  --device cuda \
  --batch-size 8 \
  --output "$OUT_DIR/exp023_style_balanced_judges_summary.json"

echo "::clab::output runs/exp023"
echo "=== EXP-023 DONE ($(date -u +%H:%M:%S)) ==="
ls -lh "$OUT_DIR"
