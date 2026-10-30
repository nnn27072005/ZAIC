# agent.py (khung)
import json, re
MAX_STEPS = 8

VN_DIGITS = {"không":"0","linh":"0","lẻ":"0","một":"1","mốt":"1","hai":"2","ba":"3","bốn":"4","tư":"4",
             "năm":"5","lăm":"5","sáu":"6","bảy":"7","bẩy":"7","tám":"8","chín":"9"}
def spoken_digits(text):
    toks = re.findall(r"\w+", text.lower())
    out = "".join(VN_DIGITS.get(t, t if t.isdigit() else "") for t in toks)
    return out

def seen_ids(prompt_text):
    return set(re.findall(r'"id":"([^"]+)"', prompt_text))

def run_agent(item, llm, tools, head_text, ToolEnv, split, root):
    env = ToolEnv(split, item["id"], root=root)         # chi tao MOT lan
    traj, last = "", None
    for _ in range(MAX_STEPS):
        raw = llm.generate(head_text + traj + "ACTION:\n")  # greedy, guided JSON
        try:
            act = json.loads(raw)
        except Exception:
            break
        if act.get("done"):
            break
        name, args = act.get("name"), act.get("arguments", {})
        if not name:
            break
        if name == "sys.ask_missing_info":
            args["params"] = sorted(args.get("params", []))
        key = (name, json.dumps(args, sort_keys=True))
        if key == last:                                  # chong lap
            break
        # kiem tra x-ref: ID phai da xuat hien trong ket qua truoc do
        props = tools[name]["parameters"].get("properties", {}) if name in tools else {}
        known = seen_ids(head_text + traj)
        bad = [k for k, v in props.items() if "x-ref" in v and k in args and str(args[k]) not in known]
        if bad:
            break                                        # hoac goi tool doc cung cap truoc, roi sinh lai
        v = env.validate(name, args)
        if not v.get("ok"):
            break                                        # hoac thu lai 1 lan kem thong bao loi
        res = env.call(name, args)
        traj += f"CALL {json.dumps(act, ensure_ascii=False, separators=(',',':'))}\nRESULT {json.dumps(res, ensure_ascii=False, separators=(',',':'))[:1500]}\n"
        last = key
        if name == "sys.ask_missing_info":
            break                                        # dung ngay sau ask_missing_info
    return env.get_tool_calls(), env.get_state_hash()
