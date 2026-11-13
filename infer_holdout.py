"""Evaluate an explicitly held-out list of labeled train examples."""
import argparse, json, sys, time
from pathlib import Path
from transformers import set_seed
import build_sft as B
import eval_lib as E
from infer import LLM, run_item


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B")
    ap.add_argument("--asr", help="Optional JSON mapping audio paths to transcripts")
    ap.add_argument("--ids", default="holdout_ids.json")
    ap.add_argument("--n", type=int, default=None)
    ap.add_argument("--q4", action="store_true")
    ap.add_argument("--max-steps", type=int, default=8)
    ap.add_argument("--pred-out", required=True)
    a = ap.parse_args()
    set_seed(42)
    root, split = Path("."), "train"
    sys.path.insert(0, str(root / split))
    from zaic_tools import ToolEnv
    tools = B.load_tools(root / split / "train_tools_catalog.json")
    fuzzy = E.fuzzy_params(root / split / "train_tools_catalog.json")
    rows = [json.loads(x) for x in (root / split / "train.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
    ids = json.loads(Path(a.ids).read_text(encoding="utf-8"))
    if not isinstance(ids, list) or len(ids) != len(set(ids)):
        raise SystemExit("IDs file must be a unique JSON list")
    sp = json.loads(Path("split.json").read_text(encoding="utf-8"))
    found = {r["id"] for r in rows}
    assigned = set(sp.get("train", [])) | set(sp.get("dev", []))
    if not set(ids) <= found:
        raise SystemExit(f"Unknown IDs: {sorted(set(ids)-found)[:10]}")
    if set(ids) & assigned:
        raise SystemExit("Holdout list overlaps split.json train/dev; refusing evaluation")
    by_id = {r["id"]: r for r in rows}
    items = [by_id[i] for i in ids]
    if a.n is not None: items = items[:a.n]
    asr = json.loads(Path(a.asr).read_text(encoding="utf-8")) if a.asr else None
    if asr is not None:
        asr = {"audio/" + k.replace("\\", "/").removeprefix("audio/"): v for k,v in asr.items()}
        needed = {t["audio"] for r in items for t in [r, *r.get("history", [])]
                  if t.get("role", "user") == "user" and t.get("audio")}
        missing = sorted(needed - asr.keys())
        if missing: raise SystemExit(f"ASR missing {len(missing)} paths; examples: {missing[:5]}")
    print(f"Loading {a.model}; adapter={a.adapter}; holdout={len(items)}", flush=True)
    llm = LLM(a.model, a.adapter, a.q4)
    out=Path(a.pred_out); out.parent.mkdir(parents=True, exist_ok=True)
    scores=[]; start=time.time()
    with out.open("w",encoding="utf-8") as f:
        for ix,it in enumerate(items,1):
            text=asr.get(it["audio"],it["audio_text"]) if asr is not None else it["audio_text"]
            get_text=(lambda t: asr.get(t["audio"],t["audio_text"])) if asr is not None else (lambda t:t["audio_text"])
            calls,state_hash,stats,raw,parsed,reason=run_item(it,llm,tools,ToolEnv,split,root,text,get_text,max_steps=a.max_steps)
            gold_hash=E.gold_hash(split,it)
            score=E.score(calls,state_hash,it["label"]["tool_calls"],gold_hash,fuzzy); scores.append(score)
            f.write(json.dumps({"id":it["id"],"input_text":text,"gold_calls":it["label"].get("tool_calls",[]),"pred_calls":calls,"state_hash_gold":gold_hash,"state_hash_pred":state_hash,"score":score,"stats":stats,"stop_reason":reason,"raw_steps":raw,"parsed_steps":parsed},ensure_ascii=False)+"\n")
            if ix%10==0 or ix==len(items): print(f"{ix}/{len(items)} mean={100*sum(scores)/len(scores):.2f}%",flush=True)
    print(f"MEAN {100*sum(scores)/len(scores):.2f} ({len(scores)} samples, {(time.time()-start)/len(scores):.1f}s/sample)")
    print(f"Saved {out}")

if __name__ == "__main__": main()
