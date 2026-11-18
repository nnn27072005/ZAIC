#!/usr/bin/env bash
set -euo pipefail

# Kaggle setup. Set PROJECT to the attached dataset directory that contains these files.
PROJECT="${PROJECT:-/kaggle/working/ZAIC}"
WORK="/kaggle/working/ZAIC"
mkdir -p "$WORK"

#  Copy only training code/data, never the old adapter or public test labels.
# cp "$PROJECT/train2.py" "$PROJECT/build_sft.py" "$WORK/"
# cp "$PROJECT/sft_train.jsonl" "$PROJECT/asr_train.json" "$PROJECT/split.json" "$PROJECT/holdout_ids.json" "$WORK/"
# cp -r "$PROJECT/train" "$WORK/"

cd "$WORK"
python -m pip install -q -U "transformers>=4.51.3" "peft>=0.15.2" accelerate bitsandbytes datasets scipy scikit-learn

python - <<'PY'
import torch
print('torch:', torch.__version__)
assert torch.cuda.is_available(), 'Enable GPU in Kaggle Notebook settings first.'
print('GPU:', torch.cuda.get_device_name(0), round(torch.cuda.get_device_properties(0).total_memory/1024**3, 1), 'GiB')
PY

export MODEL="Qwen/Qwen3.5-4B"
export MAXLEN="${MAXLEN:-2048}"
export MAX_STEPS="${MAX_STEPS:-100}"
export OUT="/kaggle/working/out_qwen35_4b"
export RESUME_FROM_CHECKPOINT="${RESUME_FROM_CHECKPOINT:-}"
python build_sft.py
python train2.py

mkdir -p /kaggle/working/adapter_export
cp -r "$OUT/final" /kaggle/working/adapter_export/final
printf '\nTraining complete. Adapter: /kaggle/working/adapter_export/final\n'
