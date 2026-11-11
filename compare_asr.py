"""Compare paired prediction JSONL files on the same dev IDs."""
import argparse
import json
from pathlib import Path


def load(path):
    data = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            data[row["id"]] = row
    return data


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("gold")
    ap.add_argument("asr")
    args = ap.parse_args()
    gold, asr = load(args.gold), load(args.asr)
    ids = sorted(gold.keys() & asr.keys())
    if not ids:
        raise SystemExit("No overlapping IDs")
    sg = sum(gold[i]["score"] for i in ids) / len(ids)
    sa = sum(asr[i]["score"] for i in ids) / len(ids)
    print(f"paired n={len(ids)} gold={100*sg:.2f}% ASR={100*sa:.2f}% delta={100*(sa-sg):+.2f} pp")
    regress = sorted((gold[i]["score"] - asr[i]["score"], i) for i in ids if gold[i]["score"] > asr[i]["score"])
    improve = sorted((asr[i]["score"] - gold[i]["score"], i) for i in ids if asr[i]["score"] > gold[i]["score"])
    print(f"ASR regressed: {len(regress)}, improved: {len(improve)}, tied: {len(ids)-len(regress)-len(improve)}")
    print("\nLargest regressions:")
    for d, i in regress[-15:][::-1]:
        g, a = gold[i], asr[i]
        print(f"\n{i}: {g['score']:.3f} -> {a['score']:.3f} (delta {-d:+.3f})")
        print("TEXT gold:", g.get("audio_text", ""))
        print("TEXT ASR :", a.get("audio_text", ""))
        print("RAW ASR OUTPUT:", a.get("raw_steps", []))
        print("GOLD CALLS:", g.get("gold_calls", []))
        print("PRED gold:", g.get("pred_calls", []))
        print("PRED ASR :", a.get("pred_calls", []))


if __name__ == "__main__":
    main()
