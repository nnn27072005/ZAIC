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
    ap.add_argument("--split", default="public_test", help="Evaluation split directory name")
    ap.add_argument("--data-root", default="/kaggle/input/datasets/nnn2775/public", help="Directory containing the split folder")
    ap.add_argument("--adapter", required=True)

    ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B")
    ap.add_argument("--asr", required=True, help="Required JSON mapping all split audio paths to ASR transcripts")
    ap.add_argument("--n", type=int, default=None)
    ap.add_argument("--q4", action="store_true")
    ap.add_argument("--pred-out", default="public_predictions.jsonl")
    ap.add_argument("--submission-out", default="submission.jsonl")
    ap.add_argument("--max-steps", type=int, default=8)
    a = ap.parse_args()

    set_seed(42)
    split = a.split
    data_root = Path(a.data_root)
    split_root = data_root / split

    # Kaggle datasets may be mounted with --data-root pointing either to the
    # parent directory or directly to the split. Locate the package explicitly.
    candidates = [split_root, data_root]
    tool_package_root = next(
        (p for p in candidates if (p / "zaic_tools" / "__init__.py").is_file()),
        None,
    )
    if tool_package_root is None:
        raise SystemExit(
            "Cannot find zaic_tools package. Expected it under either "
            f"{split_root} or {data_root}; check --data-root and dataset mount."
        )
    sys.path.insert(0, str(tool_package_root.resolve()))
    from zaic_tools import ToolEnv

    tools = B.load_tools(split_root / f"{split}_tools_catalog.json")
    rows = [json.loads(line) for line in (split_root / f"{split}.jsonl").open(encoding="utf-8") if line.strip()]
    if a.n is not None:
        rows = rows[:a.n]
    if not rows:
        raise SystemExit("No rows found in requested split")

    asr = json.load(open(a.asr, encoding="utf-8"))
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
            text = asr[item["audio"]]
            get_text = lambda t: asr[t["audio"]] if t.get("audio") in asr else t.get("audio_text", "")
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
