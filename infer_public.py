import argparse
import json
import sys
import time
from pathlib import Path

import torch  # noqa: F401 - required by infer.LLM
from transformers import set_seed

import build_sft as B
from infer import LLM, run_item


def main():
    ap = argparse.ArgumentParser(description="Run inference on the unlabeled public test split.")
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B")
    ap.add_argument("--asr", help="Optional JSON mapping public audio paths to transcripts")
    ap.add_argument("--n", type=int, default=None)
    ap.add_argument("--q4", action="store_true")
    ap.add_argument("--pred-out", default="public_predictions.jsonl")
    ap.add_argument("--submission-out", default="submission.jsonl")
    ap.add_argument("--max-steps", type=int, default=8)
    a = ap.parse_args()

    set_seed(42)
    data_root = Path("data")
    split = "public_test"
    split_root = data_root / split
    sys.path.insert(0, str(split_root))
    from zaic_tools import ToolEnv

    tools = B.load_tools(split_root / "public_test_tools_catalog.json")
    rows = [json.loads(line) for line in (split_root / "public_test.jsonl").open(encoding="utf-8") if line.strip()]
    if a.n is not None:
        rows = rows[:a.n]

    asr = json.load(open(a.asr, encoding="utf-8")) if a.asr else None
    if asr:
        asr = {"audio/" + k.replace("\\", "/").removeprefix("audio/"): v for k, v in asr.items()}
        needed = {t["audio"] for r in rows for t in [r, *r.get("history", [])]
                  if t.get("role", "user") == "user" and t.get("audio")}
        missing = sorted(needed - asr.keys())
        if missing:
            raise SystemExit(f"ASR JSON missing {len(missing)} public audio paths; examples: {missing[:5]}")

    print(f"Loading {a.model}; adapter={a.adapter}; public examples={len(rows)}")
    llm = LLM(a.model, a.adapter, a.q4)
    pred_path = Path(a.pred_out)
    sub_path = Path(a.submission_out)
    pred_path.parent.mkdir(parents=True, exist_ok=True)
    sub_path.parent.mkdir(parents=True, exist_ok=True)
    start = time.time()
    with pred_path.open("w", encoding="utf-8") as pred, sub_path.open("w", encoding="utf-8") as sub:
        for idx, item in enumerate(rows, 1):
            text = asr.get(item["audio"], item.get("audio_text", "")) if asr else item.get("audio_text", "")
            get_text = (lambda t: asr.get(t["audio"], t.get("audio_text", ""))) if asr else (lambda t: t.get("audio_text", ""))
            calls, state_hash, stats, raw_steps, parsed_steps, stop_reason = run_item(
                item, llm, tools, ToolEnv, split, data_root, text, get_text,
                max_steps=a.max_steps,
            )
            pred.write(json.dumps({
                "id": item["id"], "input_text": text, "tool_calls": calls,
                "state_hash": state_hash, "raw_steps": raw_steps,
                "parsed_steps": parsed_steps, "stop_reason": stop_reason, "stats": stats,
            }, ensure_ascii=False) + "\n")
            sub.write(json.dumps({"id": item["id"], "tool_calls": calls, "state_hash": state_hash}, ensure_ascii=False) + "\n")
            if idx % 25 == 0 or idx == len(rows):
                print(f"{idx}/{len(rows)} ({(time.time()-start)/idx:.1f}s/item)", flush=True)
    print(f"Saved predictions: {pred_path}")
    print(f"Saved submission: {sub_path}")


if __name__ == "__main__":
    main()
