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
        try:
            out = self.model.generate(**x, max_new_tokens=max_new, do_sample=False,
                                      stop_strings=["\n"], tokenizer=self.tok,
                                      pad_token_id=self.tok.eos_token_id)
        except (TypeError, ValueError):
            out = self.model.generate(**x, max_new_tokens=max_new, do_sample=False,
                                      pad_token_id=self.tok.eos_token_id)
        raw = self.tok.decode(out[0, x["input_ids"].shape[1]:], skip_special_tokens=True)
        # Nếu không có stop_strings hoặc model sinh nhiều dòng, lấy dòng đầu tiên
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
    for _ in range(max_steps):
        act = first_json(llm.generate(h + traj + "ACTION:\n"))
        if not act or act.get("done"): break
        name, args = act.get("name"), act.get("arguments", {})
        if name not in tools and name != "sys.ask_missing_info": break
        if name == "sys.ask_missing_info":
            args["params"] = sorted(args.get("params", []))
        key = (name, json.dumps(args, sort_keys=True))
        if key == last: break
        props = tools[name]["parameters"].get("properties", {}) if name in tools else {}
        ctx = h + traj
        if any("x-ref" in v and k in args and f'"{args[k]}"' not in ctx for k, v in props.items()):
            stats["blocked"] += 1; break
        if not env.validate(name, args).get("ok"):
            stats["invalid"] += 1; break
        res = env.call(name, args)
        traj += f"CALL {B.compact({'name': name, 'arguments': args})}\nRESULT {B.compact(res)}\n"
        last = key
        if name == "sys.ask_missing_info": break
    return env.get_tool_calls(), env.get_state_hash(), stats

if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B")
    ap.add_argument("--adapter")
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--q4", action="store_true")
    ap.add_argument("--shots", action="store_true")
    a = ap.parse_args()
    set_seed(42)
    split, root = "train", Path(".")
    sys.path.insert(0, str(root / split))
    from zaic_tools import ToolEnv
    tools = B.load_tools(root / split / "train_tools_catalog.json")
    fz = E.fuzzy_params(root / split / "train_tools_catalog.json")
    rows = [json.loads(l) for l in open(root / split / "train.jsonl", encoding="utf-8") if l.strip()]
    sp = json.load(open("split.json", encoding="utf-8"))
    dev = [r for r in rows if r["id"] in set(sp["dev"])][: a.n]
    few_candidates = {"train_0001", "train_0019", "train_0012", "train_0025"}
    shots = fewshot(rows, few_candidates) if a.shots else ""
    print(f"Bắt đầu tải mô hình {a.model} (q4={a.q4}, adapter={a.adapter})...")
    llm = LLM(a.model, a.adapter, a.q4)
    sc, t0 = [], time.time()
    for it in dev:
        calls, h, st = run_item(it, llm, tools, ToolEnv, split, root, it["audio_text"],
                                lambda t: t["audio_text"], shots)
        g = E.gold_hash(split, it)
        sc.append(E.score(calls, h, it["label"]["tool_calls"], g, fz))
        print(it["id"], round(sc[-1], 3), st)
    print(f"MEAN {100 * sum(sc) / len(sc):.2f}  ({len(sc)} mau, {(time.time() - t0) / len(sc):.1f}s/mau)")
