# train2.py
import glob, json, os, torch
from datasets import load_dataset
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training, PeftModel
from transformers import (AutoConfig, AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig,
                          DataCollatorForSeq2Seq, Trainer, TrainingArguments, set_seed)

NAME   = os.environ.get("MODEL", "Qwen/Qwen3.5-4B")
# T4 16 GB: start conservatively; benchmark 4096 before trying 6144/8192.
MAXLEN = int(os.environ.get("MAXLEN", "4096"))
OUT = os.environ.get("OUT", "/kaggle/working/out_qwen35_4b")


tok = AutoTokenizer.from_pretrained(NAME)
config = AutoConfig.from_pretrained(NAME)
model_ctx = getattr(config, "max_position_embeddings", None) or getattr(config, "max_sequence_length", None)
if model_ctx is None:
    text_cfg = getattr(config, "text_config", None)
    model_ctx = getattr(text_cfg, "max_position_embeddings", None) or getattr(text_cfg, "max_sequence_length", None)
if model_ctx is None:
    raise RuntimeError("Cannot determine model context length; refusing to silently truncate training examples")
if MAXLEN > model_ctx:
    raise ValueError(f"MAXLEN={MAXLEN} exceeds model context window={model_ctx}")
print(f"Model context window={model_ctx}; training max sequence length={MAXLEN}")

def encode(ex):
    p = tok(ex["prompt"], add_special_tokens=False)["input_ids"]
    c = tok(ex["completion"] + tok.eos_token, add_special_tokens=False)["input_ids"]
    if len(p) >= MAXLEN:
        # Preserve the full request/tool context while reserving room for target tokens.
        p = p[-(MAXLEN - min(len(c), 512)):]
    ids = (p + c)[-MAXLEN:]
    lab = ([-100] * len(p) + c)[-MAXLEN:]
    return {"input_ids": ids, "attention_mask": [1] * len(ids), "labels": lab}

ds = load_dataset("json", data_files="sft_train.jsonl")["train"]
ds = ds.map(encode, remove_columns=ds.column_names)

model = AutoModelForCausalLM.from_pretrained(
    NAME,
    torch_dtype=torch.float16,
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

# Start a fresh LoRA adapter for the Qwen3.5-4B baseline.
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
