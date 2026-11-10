"""Compute corpus WER/CER for ASR transcripts against train audio_text."""
import argparse
import json
import re
import unicodedata
from pathlib import Path

import jiwer


def norm(text):
    text = unicodedata.normalize("NFC", text.lower())
    return " ".join(re.sub(r"[^\w\s]", " ", text).split())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("asr_json")
    ap.add_argument("--train-jsonl", default="train/train.jsonl")
    args = ap.parse_args()
    transcripts = json.loads(Path(args.asr_json).read_text(encoding="utf-8"))
    refs, hyps, missing = [], [], []
    rows = [json.loads(line) for line in Path(args.train_jsonl).read_text(encoding="utf-8").splitlines() if line.strip()]
    for row in rows:
        pairs = [(row["audio"], row["audio_text"])]
        pairs.extend((turn["audio"], turn["audio_text"]) for turn in row.get("history", [])
                     if turn.get("role") == "user" and turn.get("audio"))
        for path, ref in pairs:
            if path not in transcripts:
                missing.append(path)
                continue
            refs.append(norm(ref))
            hyps.append(norm(transcripts[path]))
    if missing:
        print(f"WARNING: missing {len(missing)} audio paths; first: {missing[:10]}")
    if not refs:
        raise SystemExit("No aligned references found")
    print(f"Aligned utterances: {len(refs)}")
    print(f"WER {jiwer.wer(refs, hyps):.4f}  CER {jiwer.cer(refs, hyps):.4f}")


if __name__ == "__main__":
    main()
