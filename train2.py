# train2.py  (thay cho train.py; Trainer thuong + PEFT)
import json, torch
from datasets import load_dataset
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import (AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig,
                          DataCollatorForSeq2Seq, Trainer, TrainingArguments, set_seed)

NAME = "Qwen/Qwen2.5-1.5B"  # hoặc "Qwen/Qwen2.5-3B", "Qwen/Qwen2.5-7B" tùy theo GPU
MAXLEN = 4608

set_seed(42)
tok = AutoTokenizer.from_pretrained(NAME)

def encode(ex):
    p = tok(ex["prompt"], add_special_tokens=False)["input_ids"]
    c = tok(ex["completion"] + tok.eos_token, add_special_tokens=False)["input_ids"]
    ids, lab = (p + c)[-MAXLEN:], ([-100] * len(p) + c)[-MAXLEN:]
    return {"input_ids": ids, "attention_mask": [1] * len(ids), "labels": lab}

ds = load_dataset("json", data_files="sft_train.jsonl")["train"]
ds = ds.map(encode, remove_columns=ds.column_names)

# Thay torch_dtype bằng dtype để tránh cảnh báo deprecation trên transformers mới
model = AutoModelForCausalLM.from_pretrained(
    NAME, dtype=torch.float16, device_map="auto",
    quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                           bnb_4bit_compute_dtype=torch.float16))
model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
model = get_peft_model(model, LoraConfig(r=32, lora_alpha=64, lora_dropout=0.05,
                                         target_modules="all-linear", task_type="CAUSAL_LM"))

# Dùng warmup_steps=15 (tương đương ~3% của 494 total training steps) thay cho warmup_ratio
args = TrainingArguments(output_dir="out", num_train_epochs=2, per_device_train_batch_size=1,
                         gradient_accumulation_steps=16, learning_rate=1e-4,
                         lr_scheduler_type="cosine", warmup_steps=15, logging_steps=20,
                         save_strategy="epoch", fp16=True, report_to="none", seed=42)

Trainer(model=model, args=args, train_dataset=ds,
        data_collator=DataCollatorForSeq2Seq(tok, padding=True, label_pad_token_id=-100)).train()
model.save_pretrained("out/final")
