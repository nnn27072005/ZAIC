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
    c = tok(ex["completion"], add_special_tokens=False)["input_ids"]
    eos = tok.eos_token_id
    if eos is not None and (not c or c[-1] != eos):
        c.append(eos)
    if len(c) >= MAXLEN:
        # Never cut away the entire supervised answer.
        c = c[:MAXLEN]
        p = []
    else:
        p = p[-(MAXLEN - len(c)):]
    ids = p + c
    labels = [-100] * len(p) + c
    if not c or all(x == -100 for x in labels):
        raise ValueError(f"Example {ex.get('id')} has no supervised completion tokens")
    return {"input_ids": ids, "attention_mask": [1] * len(ids), "labels": labels}

ds = load_dataset("json", data_files="sft_train.jsonl")["train"]
ds = ds.map(encode, remove_columns=ds.column_names)
# Catch empty/all-masked targets before starting the expensive model load.
assert len(ds) > 0 and all(any(x != -100 for x in row["labels"]) for row in ds), "Found examples without supervised tokens"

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
    num_train_epochs=2,
    max_steps=int(os.environ.get("MAX_STEPS", "100")),
    per_device_train_batch_size=1,
    gradient_accumulation_steps=16,
    learning_rate=2e-5,
    lr_scheduler_type="cosine",
    warmup_steps=10,
    logging_steps=5,
    save_strategy="steps",
    save_steps=20,
    save_total_limit=3,
    fp16=False,
    bf16=False,
    max_grad_norm=1.0,
    report_to="none",
    seed=42,
    dataloader_num_workers=0,
)

trainer = Trainer(
    model=model,
    args=args,
    train_dataset=ds,
    data_collator=DataCollatorForSeq2Seq(tok, padding=True, label_pad_token_id=-100),
)

trainer.train(resume_from_checkpoint=os.environ.get("RESUME_FROM_CHECKPOINT") or None)
trainer.model.save_pretrained(f"{OUT}/final")
print(f"[done] Adapter đã lưu tại {OUT}/final")
