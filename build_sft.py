# build_sft.py
import json, re, sys, io, random
from pathlib import Path

SYSTEM = (
    "Bạn là trợ lý giọng nói. Mỗi bước chỉ xuất MỘT JSON hợp lệ trên một dòng: "
    '{"name":...,"arguments":{...}} hoặc {"done":true}. '
    "Chỉ dùng tool đã liệt kê và chỉ thực hiện hành động được người dùng yêu cầu. "
    "Trước khi gọi tool cần ID (x-ref), hãy gọi tool đọc/tìm kiếm phù hợp; "
    "chỉ sao chép ID nguyên văn từ kết quả tool trong TRAJECTORY, tuyệt đối không tự đoán, "
    "tạo mới hay dùng tên/mô tả thay cho ID. Nếu chưa tìm thấy ID, hãy tiếp tục tra cứu "
    "hoặc dùng sys.ask_missing_info khi thật sự thiếu thông tin. "
    "Với tham số số, hãy tự tính và xuất giá trị số cuối cùng; không xuất biểu thức như 400*30 "
    "hay 170.8-62.8. Với dữ liệu dài như mã vận đơn, chỉ sao chép đúng chuỗi đã xuất hiện "
    "trong yêu cầu/kết quả; không tự sinh hoặc kéo dài chuỗi. "
    "Thiếu tham số bắt buộc hoặc yêu cầu còn nhập nhằng -> sys.ask_missing_info. "
    "Khi đã hoàn tất mọi hành động cần thiết, xuất {\"done\":true}. "
    "Không có app phù hợp -> {\"done\":true}."
)

EXCLUDE = set()

def load_tools(path):
    cat = json.load(open(path, encoding="utf-8"))
    return {t["name"]: t for a in cat["apps"] for t in a["tools"]}

def sig(t):
    p = t.get("parameters", {})
    props, req = p.get("properties", {}), set(p.get("required", []))
    parts = []
    for k, v in props.items():
        ty = "|".join(map(str, v["enum"])) if "enum" in v else v.get("type", "string")
        flag = ""
        if "x-ref" in v:
            m = re.search(r"lấy từ ([\w.]+)", v.get("description", ""))
            flag += f" <-{m.group(1)}" if m else " <-ref"
        if v.get("x-match") == "fuzzy":
            flag += " ~"
        parts.append(f"{k}{'*' if k in req else ''}:{ty}{flag}")
    oneof = p.get("x-one-of")
    extra = f" [một trong: {' / '.join('+'.join(g) for g in oneof)}]" if oneof else ""
    return f"{t['name']}({', '.join(parts)}){extra} # {t.get('description','')[:90]}"

def tool_block(ctx, tools):
    names = [n for a in ctx["installed_apps"].values() for n in a["tools"]
             if n in tools and n.split(".")[0] not in EXCLUDE]
    return "\n".join(sig(tools[n]) for n in names) + \
           "\nsys.ask_missing_info(tool_name*:string, params*:list) # báo tham số còn thiếu"

def compact(o, limit=None):
    """Serialize JSON without truncating it; truncating by characters can corrupt targets/context."""
    return json.dumps(o, ensure_ascii=False, separators=(",", ":"))

def normalize_call(call):
    if call.get("name") == "sys.ask_missing_info":
        args = dict(call.get("arguments", {}))
        if "params" in args and isinstance(args["params"], list):
            args["params"] = sorted(args["params"])
        return {"name": call["name"], "arguments": args}
    return call

def fmt_history(history, get_text):
    out = []
    for t in history:
        if t["role"] == "user":
            out.append("USER: " + get_text(t))
        else:
            out.append("ASSISTANT: " + t.get("text", ""))
            for c, r in zip(t.get("tool_calls", []), t.get("tool_results", [])):
                out.append(f"  CALL {compact(normalize_call(c))}\n  RESULT {compact(r)}")
    return "\n".join(out) or "(không có)"

def head(item, tools, user_text, get_text):
    c = item["context"]; pr = c["user_profile"]
    prof = {k: pr[k] for k in ("name", "home_address", "work_address", "city") if k in pr}
    return (f"{SYSTEM}\n\n[TOOLS]\n{tool_block(c, tools)}\n\n"
            f"[CONTEXT] now={c['current_time']} tz={c['timezone']} profile={compact(prof)}\n\n"
            f"[HISTORY]\n{fmt_history(item['history'], get_text)}\n\n"
            f"[REQUEST]\n{user_text}\n\n[TRAJECTORY]\n")

def steps(item, tools, user_text, get_text):
    h = head(item, tools, user_text, get_text)
    calls, results = item["label"]["tool_calls"], item["label"]["tool_results"]
    out = []
    for i in range(len(calls) + 1):
        traj = "".join(f"CALL {compact(normalize_call(calls[j]))}\nRESULT {compact(results[j])}\n" for j in range(i))
        tgt = compact(normalize_call(calls[i])) if i < len(calls) else '{"done":true}'
        out.append({"id": item["id"], "prompt": h + traj + "ACTION:\n", "completion": tgt})
    return out

if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    R = Path("train")
    if not (R / "train.jsonl").exists():
        R = Path("data")
    tools = load_tools(R / "train_tools_catalog.json")
    asr_path = Path("asr_train.json")
    asr = json.load(open(asr_path, encoding="utf-8")) if asr_path.exists() else {}
    if not asr:
        raise SystemExit("ERROR: asr_train.json missing or empty; refusing to build gold-only SFT data")
    rng = random.Random(42)
    print(f"Loaded ASR transcripts: {len(asr)}")
    
    # Load and validate the split, then explicitly keep the held-out IDs out of SFT.
    sp_path = Path("split.json")
    if not sp_path.exists():
        raise SystemExit("ERROR: split.json is required; refusing to build an unpartitioned SFT set")
    sp = json.load(open(sp_path, encoding="utf-8"))
    EXCLUDE = set(sp.get("H", []))
    train_ids = set(sp.get("train", []))
    if not train_ids:
        raise SystemExit("ERROR: split.json has no train IDs")

    holdout_path = Path("holdout_ids.json")
    if not holdout_path.exists():
        raise SystemExit("ERROR: holdout_ids.json is required; refusing to build SFT without holdout exclusion")
    holdout_list = json.load(open(holdout_path, encoding="utf-8"))
    if not isinstance(holdout_list, list) or len(holdout_list) != len(set(holdout_list)):
        raise SystemExit("ERROR: holdout_ids.json must be a unique JSON list")
    holdout_ids = set(holdout_list)
    if train_ids & holdout_ids:
        raise SystemExit(f"ERROR: holdout overlaps split train IDs: {sorted(train_ids & holdout_ids)[:10]}")
    if train_ids & set(sp.get("dev", [])):
        raise SystemExit("ERROR: split train/dev overlap")
    print(f"Loaded split.json: EXCLUDE={sorted(EXCLUDE)}, {len(train_ids)} train IDs")
    print(f"Holdout exclusion verified: {len(holdout_ids)} IDs")

    # 2. Build sft_train.jsonl (clean training set with H excluded)
    out_file = "sft_train.jsonl" if train_ids else "sft.jsonl"
    count = 0
    included_ids = set()
    with open(out_file, "w", encoding="utf-8") as f:
        for line in open(R / "train.jsonl", encoding="utf-8"):
            if not line.strip(): continue
            it = json.loads(line)
            # The source JSONL contains train, dev, and holdout rows; select only
            # split.json train IDs. The disjointness check above guarantees holdout
            # rows cannot pass this filter.
            if it["id"] not in train_ids:
                continue
            if it["id"] in holdout_ids:
                raise SystemExit(f"ERROR: holdout ID selected for SFT: {it['id']}")
            included_ids.add(it["id"])
            use_asr = it.get("audio") in asr and rng.random() < 0.5
            text = asr[it["audio"]] if use_asr else it["audio_text"]
            if use_asr:
                get_text = lambda t, transcripts=asr: transcripts.get(t.get("audio"), t["audio_text"])
            else:
                get_text = lambda t: t["audio_text"]
            for s in steps(it, tools, text, get_text):
                f.write(json.dumps(s, ensure_ascii=False) + "\n")
                count += 1
    missing_train = train_ids - included_ids
    if missing_train:
        raise SystemExit(f"ERROR: {len(missing_train)} split train IDs missing from source rows; examples={sorted(missing_train)[:10]}")
    if included_ids & holdout_ids:
        raise SystemExit("ERROR: generated SFT includes holdout IDs")
    print(f"Đã tạo {out_file}: {count} bước SFT từ {len(included_ids)} train IDs; holdout={len(holdout_ids)} loại trừ.")
