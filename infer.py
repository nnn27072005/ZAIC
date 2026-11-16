# infer.py
import argparse, json, sys, time, io
from pathlib import Path
try:
    import torch
    no_grad = torch.no_grad
except ImportError:
    torch = None
    def no_grad():
        def dec(f): return f
        return dec
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, set_seed
import build_sft as B
import eval_lib as E

def first_json(s):
    i = s.find("{")
    if i < 0: return None
    d, ins, esc = 0, False, False
    for j in range(i, len(s)):
        ch = s[j]
        if ins:
            if esc: esc = False
            elif ch == "\\": esc = True
            elif ch == '"': ins = False
        elif ch == '"': ins = True
        elif ch == "{": d += 1
        elif ch == "}":
            d -= 1
            if d == 0:
                try: return json.loads(s[i:j + 1])
                except Exception: return None
    return None

class LLM:
    def __init__(self, name, adapter=None, q4=False):
        self.tok = AutoTokenizer.from_pretrained(name)
        kw = {"torch_dtype": torch.float16, "device_map": "auto"}
        if q4:
            kw["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.float16)
        self.model = AutoModelForCausalLM.from_pretrained(name, **kw)
        if adapter:
            from peft import PeftModel
            self.model = PeftModel.from_pretrained(self.model, adapter)
        self.model.eval()

    @no_grad()
    def generate(self, prompt, max_new=200):
        x = self.tok(prompt, return_tensors="pt").to(self.model.device)
        out = self.model.generate(
            **x, max_new_tokens=max_new, do_sample=False,
            pad_token_id=self.tok.eos_token_id,
        )
        raw = self.tok.decode(out[0, x["input_ids"].shape[1]:], skip_special_tokens=True)
        # Keep only the first output line; each action must be one-line JSON.
        if "\n" in raw:
            raw = raw.split("\n", 1)[0]
        return raw

def fewshot(rows, ids):
    parts = []
    for r in rows:
        if r["id"] not in ids: continue
        s = f"[VÍ DỤ]\n[REQUEST]\n{r['audio_text']}\n[TRAJECTORY]\n"
        for c, res in zip(r["label"]["tool_calls"], r["label"]["tool_results"]):
            s += f"CALL {B.compact(B.normalize_call(c))}\nRESULT {B.compact(res)}\n"
        parts.append(s + 'ACTION:\n{"done":true}\n')
    return "\n".join(parts)

def run_item(item, llm, tools, ToolEnv, split, root, text, get_text, shots="", max_steps=8):
    env = ToolEnv(split, item["id"], root=root)                  # mot lan duy nhat
    h = B.head(item, tools, text, get_text)
    if shots: h = h.replace("\n\n[TOOLS]", "\n\n" + shots + "\n\n[TOOLS]", 1)
    traj, last, stats = "", None, {"blocked": 0, "invalid": 0}
    raw_steps, parsed_steps, stop_reason = [], [], "max_steps"
    for _ in range(max_steps):
        raw = llm.generate(h + traj + "ACTION:\n")
        raw_steps.append(raw)
        act = first_json(raw)
        parsed_steps.append(act)
        if not act:
            stop_reason = "invalid_json"
            break
        if act.get("done"):
            stop_reason = "done"
            break
        name, args = act.get("name"), act.get("arguments", {})
        if not isinstance(args, dict):
            stop_reason = "invalid_arguments_type"
            break
        if name not in tools and name != "sys.ask_missing_info":
            stop_reason = "unknown_tool"
            break
        if name == "sys.ask_missing_info":
            args["params"] = sorted(args.get("params", []))
        key = (name, json.dumps(args, sort_keys=True))
        if key == last:
            stop_reason = "repeated_call"
            break
        props = tools[name]["parameters"].get("properties", {}) if name in tools else {}
        ctx = h + traj
        if any("x-ref" in v and k in args and f'"{args[k]}"' not in ctx for k, v in props.items()):
            stats["blocked"] += 1
            stop_reason = "blocked_x_ref"
            break
        validation = env.validate(name, args)
        if not validation.get("ok"):
            stats["invalid"] += 1
            stop_reason = "invalid_schema"
            break
        res = env.call(name, args)
        traj += f"CALL {B.compact({'name': name, 'arguments': args})}\nRESULT {B.compact(res)}\n"
        last = key
        if name == "sys.ask_missing_info":
            stop_reason = "ask_missing_info"
            break
    return env.get_tool_calls(), env.get_state_hash(), stats, raw_steps, parsed_steps, stop_reason

if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B")
    ap.add_argument("--adapter")
    ap.add_argument("--asr", help="JSON mapping audio paths to ASR transcripts")
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--q4", action="store_true")
    ap.add_argument("--shots", action="store_true")
    ap.add_argument("--pred-out", default="predictions.jsonl",
                    help="JSONL path for detailed predictions; use 'none' to disable")
    ap.add_argument("--max-steps", type=int, default=8)
    a = ap.parse_args()
    set_seed(42)
    split, root = "train", Path(".")
    sys.path.insert(0, str(root / split))
    from zaic_tools import ToolEnv
    tools = B.load_tools(root / split / "train_tools_catalog.json")
    fz = E.fuzzy_params(root / split / "train_tools_catalog.json")
    rows = [json.loads(l) for l in open(root / split / "train.jsonl", encoding="utf-8") if l.strip()]
    sp = json.load(open("split.json", encoding="utf-8"))
    asr = json.load(open(a.asr, encoding="utf-8")) if a.asr else None
    if asr:
        # Accept keys relative to either the dataset root (audio/...) or audio/ itself.
        asr = {("audio/" + k.replace("\\\\", "/").removeprefix("audio/")): v
               for k, v in asr.items()}
    dev = [r for r in rows if r["id"] in set(sp["dev"])][: a.n]
    if asr:
        needed = set()
        for r in dev:
            if r.get("audio"): needed.add(r["audio"])
            needed.update(t["audio"] for t in r.get("history", [])
                          if t.get("role") == "user" and t.get("audio"))
        missing = sorted(needed - asr.keys())
        if missing:
            raise SystemExit(f"ASR JSON thiếu {len(missing)} audio; ví dụ: {missing[:5]}")
    few_candidates = {"train_0001", "train_0019", "train_0012", "train_0025"}
    shots = fewshot(rows, few_candidates) if a.shots else ""
    print(f"Bắt đầu tải mô hình {a.model} (q4={a.q4}, adapter={a.adapter})...")
    llm = LLM(a.model, a.adapter, a.q4)
    sc, t0 = [], time.time()
    pred_file = None if a.pred_out.lower() == "none" else open(a.pred_out, "w", encoding="utf-8")
    try:
        for it in dev:
            text = asr.get(it["audio"], it["audio_text"]) if asr else it["audio_text"]
            get_text = (lambda t: asr.get(t["audio"], t["audio_text"])) if asr else (lambda t: t["audio_text"])
            calls, state_hash, st, raw_steps, parsed_steps, stop_reason = run_item(
                it, llm, tools, ToolEnv, split, root, text,
                get_text, shots, max_steps=a.max_steps)
            g = E.gold_hash(split, it)
            score = E.score(calls, state_hash, it["label"]["tool_calls"], g, fz)
            sc.append(score)
            print(it["id"], round(score, 3), st)
            if pred_file:
                record = {
                    "id": it["id"],
                    "audio_text": it["audio_text"],
                    "input_text": text,
                    "gold_calls": it["label"].get("tool_calls", []),
                    "pred_calls": calls,
                    "raw_steps": raw_steps,
                    "parsed_steps": parsed_steps,
                    "stop_reason": stop_reason,
                    "state_hash_gold": g,
                    "state_hash_pred": state_hash,
                    "score": score,
                    "stats": st,
                }
                pred_file.write(json.dumps(record, ensure_ascii=False) + "\n")
    finally:
        if pred_file:
            pred_file.close()
    print(f"MEAN {100 * sum(sc) / len(sc):.2f}  ({len(sc)} mau, {(time.time() - t0) / len(sc):.1f}s/mau)")
