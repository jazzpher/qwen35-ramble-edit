#!/bin/bash
# Rebuild the edited checkpoint from the public base model. ~1 second for the patch itself.
set -e
BASE=${BASE:-Qwen/Qwen3.5-0.8B}
OUT=${1:-qwen35-0.8b-noloop}
python -c "
from huggingface_hub import snapshot_download
snapshot_download('$BASE', local_dir='$OUT.base', allow_patterns=['*.json','*.safetensors','*.txt','*.jinja'])
"
python scripts/patch_think_row.py "$OUT.base" "$OUT" --beta 0.65
echo "done -> $OUT"
echo "optional: convert to GGUF"
echo "  python convert_hf_to_gguf.py $OUT --outtype f16 --outfile $OUT-f16.gguf"
echo "  llama-quantize $OUT-f16.gguf $OUT-q8.gguf Q8_0 8"
