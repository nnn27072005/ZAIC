import json, random, sys, io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
from collections import Counter

rows = [json.loads(l) for l in open("train/train.jsonl", encoding="utf-8") if l.strip()]

def apps_of(r):
    s = set()
    for c in r["label"]["tool_calls"]:
        n = c["arguments"]["tool_name"] if c["name"] == "sys.ask_missing_info" else c["name"]
        s.add(n.split(".")[0])
    return s

def hist_apps(r):
    return {c["name"].split(".")[0] for t in r.get("history", [])
            for c in t.get("tool_calls", []) if not c["name"].startswith("sys.")}

cnt = Counter(a for r in rows for a in apps_of(r))
cand = sorted(a for a, n in cnt.items() if 20 <= n <= 90)
random.seed(0)
H = set(random.sample(cand, min(8, len(cand))))

dev_unseen = [r for r in rows if apps_of(r) & H]
train_set  = [r for r in rows if not (apps_of(r) & H) and not (hist_apps(r) & H)]
leaked_history_only = [r for r in rows if not (apps_of(r) & H) and (hist_apps(r) & H)]

json.dump({"H": sorted(H), "dev": [r["id"] for r in dev_unseen],
           "train": [r["id"] for r in train_set]}, open("split.json", "w", encoding="utf-8"), indent=2)

print("App giữ lại (H):", sorted(H))
print("dev_unseen (label có app thuộc H):", len(dev_unseen))
print("train_set (sạch cả label lẫn history):", len(train_set))
print("Mẫu bị loại do rò rỉ history:", len(leaked_history_only))

# Kiểm tra 4 mẫu fewshot
few_ids = {"train_0001", "train_0019", "train_0012", "train_0025"}
train_ids = set(r["id"] for r in train_set)
dev_ids = set(r["id"] for r in dev_unseen)
for fid in sorted(few_ids):
    status = "trong train_set" if fid in train_ids else ("trong dev_unseen" if fid in dev_ids else "bị loại")
    print(f"Mẫu few-shot {fid}: {status}")
