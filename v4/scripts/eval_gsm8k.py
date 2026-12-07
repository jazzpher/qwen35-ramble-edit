import json, os, random, re, sys, time, urllib.request
from concurrent.futures import ThreadPoolExecutor

SUFFIX = "\nPlease reason step by step, and put your final answer within \\boxed{}."
HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "..", "results")
DEFAULT_QS = os.path.join(HERE, "..", "data", "gsm8k_test.jsonl")

def last_boxed(t):
    out = None; i = 0
    while True:
        j = t.find("\\boxed{", i)
        if j < 0: return out
        k = j + 7; d = 1
        while k < len(t) and d:
            d += {"{": 1, "}": -1}.get(t[k], 0); k += 1
        out = t[j + 7:k - 1]; i = k

def num(s):
    if s is None: return None
    s = s.replace(",", "").replace("\\$", "").replace("$", "").replace("\\%", "").replace("%", "")
    s = re.sub(r"\\text\{[^}]*\}", "", s)
    s = re.sub(r"\\(dfrac|frac)\{(-?\d+)\}\{(\d+)\}",
               lambda m: str(float(m.group(2)) / float(m.group(3))), s)
    m = re.findall(r"-?\d+(?:\.\d+)?", s)
    return float(m[-1]) if m else None

def tail_dup(text, n=8, tail=400):
    w = text.split()
    if len(w) < n + tail // 4: return 0.0
    seen = set(); flags = []
    for i in range(len(w) - n + 1):
        g = tuple(w[i:i + n]); flags.append(g in seen); seen.add(g)
    t = flags[-tail:]
    return sum(t) / len(t) if t else 0.0

def has_gold(text, gold):
    g = float(gold)
    for x in re.findall(r"-?\d[\d,]*(?:\.\d+)?", text):
        try:
            if abs(float(x.replace(",", "")) - g) < 1e-6: return True
        except Exception: pass
    return False

def run_one(p, port, cap):
    body = {"messages": [{"role": "user", "content": p["question"] + SUFFIX}], "max_tokens": cap,
            "temperature": 0.6, "top_p": 0.95, "top_k": 20, "presence_penalty": float(os.environ.get("PP","1.5")),
            "seed": int(os.environ.get("SEED", "0")),
            "chat_template_kwargs": {"enable_thinking": os.environ.get("NOTHINK","0") != "1"}}
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions",
                                 json.dumps(body).encode(), {"Content-Type": "application/json"})
    t = time.time()
    r = json.load(urllib.request.urlopen(req, timeout=7200))
    m = r["choices"][0]["message"]
    reas = m.get("reasoning_content") or ""; ans = m.get("content") or ""
    b = last_boxed(ans); v = num(b)  # strict: only a box in the answer counts
    ok = v is not None and abs(v - float(p["gold"])) < 1e-6
    return {**p, "pred": b, "correct": ok, "finish": r["choices"][0]["finish_reason"],
            "tokens": r["usage"]["completion_tokens"], "sec": round(time.time() - t, 1),
            "cap": cap, "budget": int(os.environ.get("BUDGET", "-1")),
            "forced": int(os.environ.get("BUDGET", "-1")) >= 0,
            "answer_text": ans, "reasoning": reas}

def summarize(rs):
    n = len(rs)
    if not n: return {}
    cap = [r["finish"] == "length" for r in rs]
    txt = lambda r: (r.get("reasoning") or "") + (r.get("answer_text") or "")
    return {"n": n,
            "correct": round(sum(r["correct"] for r in rs) / n, 3),
            "completed_correct": round(sum(r["correct"] and r["finish"] == "stop" for r in rs) / n, 3),
            "hit_cap": round(sum(cap) / n, 3),
            "kept_going": round(sum(c and has_gold(r.get("reasoning") or "", r["gold"]) for c, r in zip(cap, rs)) / n, 3),
            "loop_rate": round(sum(c and tail_dup(txt(r)) >= 0.5 for c, r in zip(cap, rs)) / n, 3),
            "closed_thinking": round(sum(bool(r.get("answer_text")) for r in rs) / n, 3),
            "mean_tokens": round(sum(r["tokens"] for r in rs) / n),
            "tokens_of_correct": [r["tokens"] for r in rs if r["correct"]]}

if __name__ == "__main__":
    tag, port = sys.argv[1], int(sys.argv[2])
    n = int(sys.argv[3]) if len(sys.argv) > 3 else 12
    cap = int(sys.argv[4]) if len(sys.argv) > 4 else 6000
    conc = int(sys.argv[5]) if len(sys.argv) > 5 else 4
    os.makedirs(RESULTS, exist_ok=True)
    out = os.path.join(RESULTS, f"{tag}_gsm8k.jsonl")
    probs = [json.loads(l) for l in open(os.environ.get("QS", DEFAULT_QS))]
    random.Random(0).shuffle(probs)   # same shuffle as eval_budget.py: a given n is the same problems
    probs = probs[:n]
    res = [json.loads(l) for l in open(out)] if os.path.exists(out) else []
    done = {r["idx"] for r in res}
    probs = [p for p in probs if p["idx"] not in done]
    t0 = time.time()
    with ThreadPoolExecutor(conc) as ex, open(out, "a") as f:
        for r in ex.map(lambda p: run_one(p, port, cap), probs):
            res.append(r); f.write(json.dumps(r) + "\n"); f.flush()
            print(r["idx"], r["finish"], r["tokens"], "OK" if r["correct"] else "x", flush=True)
    s = summarize(res); s["label"] = tag; s["cap"] = cap
    s["minutes"] = round((time.time() - t0) / 60, 1)
    json.dump(s, open(os.path.join(RESULTS, f"{tag}_summary.json"), "w"), indent=1)
    print(json.dumps(s))
