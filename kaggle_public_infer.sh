#!/usr/bin/env bash
set -euo pipefail
MODEL="${MODEL:-Qwen/Qwen2.5-1.5B}"
ADAPTER="${ADAPTER:-/kaggle/working/out_holdout_safe/final}"
ASR="${ASR:-/kaggle/working/asr_public.json}"
DATA_ROOT="${DATA_ROOT:-/kaggle/input/datasets/nnn2775/public}"
python /kaggle/working/infer_public.py \
  --split public_test \
  --data-root "$DATA_ROOT" \
  --model "$MODEL" \
  --adapter "$ADAPTER" \
  --asr "$ASR" \
  --q4 \
  --pred-out /kaggle/working/public_predictions.jsonl \
  --submission-out /kaggle/working/submission.jsonl
