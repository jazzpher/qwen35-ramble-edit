"""Eval on the non-math probe set (results/probe.jsonl).

Same sampler as eval_gsm8k.py (T=0.6, top_p .95, top_k 20, PP=1.5, seed 0) so numbers are
comparable with the GSM8K runs. Adds the diagnostics that matter off-domain: does the model
close its thinking block at all, how many times, and does it terminate.

usage: python eval_probe.py <tag> <port> [n] [cap] [conc]
env:   NOTHINK=1, QS=<probe.jsonl>
"""
import json, os, re, sys, time, urllib.request
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
RESULTS = os.path.join(ROOT, "v4", "results")
MODELS = os.environ.get("MODELS", os.path.join(ROOT, "work"))

def last_boxed(t):
    out = None; i = 0
    while True:
        j = t.find("\\boxed{", i)
        if j < 0: return out
        k = j + 7; d = 1
        while k < len(t) and d:
            d += {"{": 1, "}": -1}.get(t[k], 0); k += 1
        out = t[j + 7:k - 1]; i = k

def pred_of(text, kind):
    b = last_boxed(text)
    if kind in ("date_understanding", "logical_deduction_three_objects"):
        m = re.search(r"\b([A-F])\b", (b or "").upper())
        if m: return m.group(1)
        m = re.findall(r"\(([A-F])\)", text.upper())     # unboxed fallback
        return m[-1] if m else None
    if kind == "navigate":
        t = (b or "").strip().lower()
        if t.startswith("yes"): return "yes"
        if t.startswith("no"): return "no"
        m = re.findall(r"\b(yes|no)\b", text.lower())
        return m[-1] if m else None
    return (b or "").strip()[:40] or None

def run_one(p, port, cap):
    body = {"messages": [{"role": "user", "content": p["question"]}], "max_tokens": cap,
            "temperature": 0.6, "top_p": 0.95, "top_k": 20, "presence_penalty": 1.5, "seed": 0,
            "chat_template_kwargs": {"enable_thinking": os.environ.get("NOTHINK", "0") != "1"}}
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions",
                                 json.dumps(body).encode(), {"Content-Type": "application/json"})
    t = time.time()
    r = json.load(urllib.request.urlopen(req, timeout=7200))
    m = r["choices"][0]["message"]
    reas = m.get("reasoning_content") or ""; ans = m.get("content") or ""
    text = reas + ans
    pr = pred_of(text, p["kind"])
    ok = None if p["gold"] is None else (pr == p["gold"])
    return {**p, "pred": pr, "correct": ok, "finish": r["choices"][0]["finish_reason"],
            "tokens": r["usage"]["completion_tokens"], "sec": round(time.time() - t, 1),
            "n_think_close": text.count("</think>"), "n_think_open": text.count("<think>"),
            "has_boxed": "\\boxed{" in text, "answer_text": ans, "reasoning": reas}

def summarize(rs):
    out = {}
    for kind in sorted({r["kind"] for r in rs}):
        g = [r for r in rs if r["kind"] == kind]
        cap = [r["finish"] == "length" for r in g]
        row = {"n": len(g),
               "hit_cap": round(sum(cap) / len(g), 2),
               "closed_thinking": round(sum(r["n_think_close"] > 0 for r in g) / len(g), 2),
               "restarts": round(sum(max(0, r["n_think_close"] - 1) for r in g) / len(g), 2),
               "mean_tokens": round(sum(r["tokens"] for r in g) / len(g))}
        if g[0]["gold"] is not None:
            row["correct"] = round(sum(bool(r["correct"]) for r in g) / len(g), 2)
        out[kind] = row
    return out

if __name__ == "__main__":
    tag, port = sys.argv[1], int(sys.argv[2])
    n = int(sys.argv[3]) if len(sys.argv) > 3 else 99
    cap = int(sys.argv[4]) if len(sys.argv) > 4 else 6000
    conc = int(sys.argv[5]) if len(sys.argv) > 5 else 4
    os.makedirs(RESULTS, exist_ok=True)
    out = os.path.join(RESULTS, f"{tag}_probe.jsonl")
    probs = [json.loads(l) for l in open(os.environ.get("QS", os.path.join(RESULTS, "probe.jsonl")))][:n]
    res = [json.loads(l) for l in open(out)] if os.path.exists(out) else []
    done = {r["idx"] for r in res}
    probs = [p for p in probs if p["idx"] not in done]
    t0 = time.time()
    with ThreadPoolExecutor(conc) as ex, open(out, "a") as f:
        for r in ex.map(lambda p: run_one(p, port, cap), probs):
            res.append(r); f.write(json.dumps(r) + "\n"); f.flush()
            print(f'{r["idx"]:2d} {r["kind"][:24]:24s} {r["finish"]:6s} {r["tokens"]:5d} '
                  f'thk={r["n_think_close"]:2d} pred={str(r["pred"])[:6]:6s} '
                  f'{"OK" if r["correct"] else ("--" if r["correct"] is None else " x")}', flush=True)
    s = summarize(res); s["label"] = tag; s["cap"] = cap
    s["minutes"] = round((time.time() - t0) / 60, 1)
    json.dump(s, open(os.path.join(RESULTS, f"{tag}_probe_summary.json"), "w"), indent=1)
    print(json.dumps(s, indent=1))
