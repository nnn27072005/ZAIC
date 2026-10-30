import json, wave, statistics as st
from collections import Counter, defaultdict
from pathlib import Path

R = Path("data")
rows = [json.loads(l) for l in open(R / "train.jsonl", encoding="utf-8") if l.strip()]

print("so call/mau:", sorted(Counter(len(r["label"]["tool_calls"]) for r in rows).items()))
print("gold rong:", sum(1 for r in rows if not r["label"]["tool_calls"]))
print("co ask_missing_info:", sum(any(c["name"] == "sys.ask_missing_info" for c in r["label"]["tool_calls"]) for r in rows))
print("co history:", sum(bool(r["history"]) for r in rows), "/", len(rows))
print("gold co ok:false:", sum(1 for r in rows for x in r["label"]["tool_results"] if not x.get("ok", True)))

tools = Counter(c["name"] for r in rows for c in r["label"]["tool_calls"])
keys = defaultdict(Counter)
for r in rows:
    for c in r["label"]["tool_calls"]:
        keys[c["name"]].update(c["arguments"].keys())
for t, n in tools.most_common():
    print(t, n, dict(keys[t]))

apps = [len(r["context"]["installed_apps"]) for r in rows]
print("app/mau: mean", round(st.mean(apps), 1), "max", max(apps))

durs = []
for r in rows:
    with wave.open(str(R / r["audio"])) as w:
        durs.append(w.getnframes() / w.getframerate())
print("audio (s): mean", round(st.mean(durs), 1), "max", round(max(durs), 1))