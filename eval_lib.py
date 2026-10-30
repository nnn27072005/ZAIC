import json, sys, unicodedata
from collections import Counter
from pathlib import Path

ROOT = Path(".")

def _tok(v):
    return unicodedata.normalize("NFC", str(v).lower()).split()

def token_f1(a, b):
    ta, tb = _tok(a), _tok(b)
    if not ta and not tb:
        return 1.0
    common = sum((Counter(ta) & Counter(tb)).values())
    if common == 0:
        return 0.0
    p, r = common / len(ta), common / len(tb)
    return 2 * p * r / (p + r)

def fuzzy_params(catalog_path):
    cat = json.load(open(catalog_path, encoding="utf-8"))
    out = set()
    for app in cat["apps"]:
        for t in app["tools"]:
            for k, v in t.get("parameters", {}).get("properties", {}).items():
                if v.get("x-match") == "fuzzy":
                    out.add((t["name"], k))
    return out

def call_match(p, g, fuzzy):
    if p["name"] != g["name"]:
        return False
    pa, ga = p.get("arguments", {}), g.get("arguments", {})
    if set(pa) != set(ga):
        return False
    for k in ga:
        if (g["name"], k) in fuzzy:
            if token_f1(pa[k], ga[k]) <= 0.6:
                return False
        elif pa[k] != ga[k]:
            return False
    return True

def max_matching(pred, gold, fuzzy):
    adj = [[j for j, g in enumerate(gold) if call_match(p, g, fuzzy)] for p in pred]
    owner = {}
    def aug(i, seen):
        for j in adj[i]:
            if j in seen:
                continue
            seen.add(j)
            if j not in owner or aug(owner[j], seen):
                owner[j] = i
                return True
        return False
    return sum(aug(i, set()) for i in range(len(pred)))

def score(pred_calls, pred_hash, gold_calls, gold_hash, fuzzy):
    if not gold_calls:
        return 1.0 if not pred_calls else 0.0
    m = max_matching(pred_calls, gold_calls, fuzzy)
    if pred_hash != gold_hash or m == 0:
        return 0.0
    p, r = m / len(pred_calls), m / len(gold_calls)   # P = M/(M+U), U = len(pred)-M
    return 2 * p * r / (p + r)

def gold_hash(split, item):
    """Replay gold calls trong ToolEnv de lay hash gold (chi dung cho train)."""
    sys.path.insert(0, str(ROOT / split))
    from zaic_tools import ToolEnv
    env = ToolEnv(split, item["id"], root=ROOT)
    for c in item["label"]["tool_calls"]:
        env.call(c["name"], c["arguments"])
    return env.get_state_hash()