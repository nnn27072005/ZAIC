# train2.py
import glob, json, os, torch
from datasets import load_dataset
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training, PeftModel
from transformers import (AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig,
                          DataCollatorForSeq2Seq, Trainer, TrainingArguments, set_seed)

NAME   = "Qwen/Qwen2.5-1.5B"
MAXLEN = 4608
# Train from scratch on mixed ASR/gold SFT data; do not resume the prior adapter.
OUT = "/kaggle/working/out_mixed"

set_seed(42)
tok = AutoTokenizer.from_pretrained(NAME)

def encode(ex):
    p = tok(ex["prompt"], add_special_tokens=False)["input_ids"]
    c = tok(ex["completion"] + tok.eos_token, add_special_tokens=False)["input_ids"]
    ids = (p + c)[-MAXLEN:]
    lab = ([-100] * len(p) + c)[-MAXLEN:]
    return {"input_ids": ids, "attention_mask": [1] * len(ids), "labels": lab}

ds = load_dataset("json", data_files="sft_train.jsonl")["train"]
ds = ds.map(encode, remove_columns=ds.column_names)

model = AutoModelForCausalLM.from_pretrained(
    NAME,
    dtype=torch.float16,
    device_map="auto",
    quantization_config=BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
    ),
)
model = prepare_model_for_kbit_training(
    model,
    use_gradient_checkpointing=True,
    gradient_checkpointing_kwargs={"use_reentrant": False},
)

# Start a fresh LoRA adapter for the mixed-transcript experiment.
model = get_peft_model(model, LoraConfig(
    r=32, lora_alpha=64, lora_dropout=0.05,
    target_modules="all-linear", task_type="CAUSAL_LM",
))

model.print_trainable_parameters()

args = TrainingArguments(
    output_dir=OUT,
    num_train_epochs=2,          # tổng 2 epoch; epoch 1 đã xong → chạy epoch 2
    per_device_train_batch_size=1,
    gradient_accumulation_steps=16,
    learning_rate=1e-4,
    lr_scheduler_type="cosine",
    warmup_steps=15,
    logging_steps=20,
    save_strategy="steps",
    save_steps=40,               # lưu mỗi 40 bước, không sợ mất khi Kaggle ngắt
    save_total_limit=4,
    fp16=True,
    report_to="none",
    seed=42,
)

trainer = Trainer(
    model=model,
    args=args,
    train_dataset=ds,
    data_collator=DataCollatorForSeq2Seq(tok, padding=True, label_pad_token_id=-100),
)

trainer.train()
trainer.model.save_pretrained(f"{OUT}/final")
print(f"[done] Adapter đã lưu tại {OUT}/final")
