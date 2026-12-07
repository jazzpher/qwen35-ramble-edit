"""GSM8K eval with a thinking budget, against a llama.cpp server (native /completion API).

Thinking stops after think_budget tokens. If the model has not closed its thinking block by then,
the script closes it (FORCE) and lets the model write the answer. think_budget -1 means no forcing:
the model gets the whole cap and only its own </think> ends the thinking.

usage: python eval_budget.py <label> <port> <n> <total_cap> <think_budget> [concurrency]
  e.g. python eval_budget.py force2k 8080 200 8192 2048
       python eval_budget.py noforce 8080 200 32000 -1     (also gives the cap sweep, see ci.py)
env: QS=<jsonl>  default data/gsm8k_test.jsonl (GSM8K raw lines, or {"question","gold"} lines)
     PP=1.5      presence penalty, as in eval_gsm8k.py
     SEED=0      sampler seed; run several seeds (label each one, e.g. s0, s1, s2) and pool them with ci.py
Writes results/budget_<label>.jsonl and prints the report from ci.py.
Scoring is strict: only a \\boxed{} in the answer after the thinking block counts.
"""
import json, os, random, sys, time, urllib.request
from concurrent.futures import ThreadPoolExecutor

from eval_gsm8k import SUFFIX, last_boxed, num
from ci import report

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "..", "results")
DEFAULT_QS = os.path.join(HERE, "..", "data", "gsm8k_test.jsonl")
FORCE = "\n\nI have to give the final answer now.\n</think>\n\n"
SAMPLING = {"temperature": 0.6, "top_p": 0.95, "top_k": 20,
            "presence_penalty": float(os.environ.get("PP", "1.5")), "seed": int(os.environ.get("SEED", "0"))}


def post(port, path, body):
    req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(req, timeout=7200))


def load(path):
    rows = []
    for i, line in enumerate(open(path)):
        r = json.loads(line)
        gold = r["gold"] if "gold" in r else r["answer"].split("####")[-1]
        rows.append({"idx": r.get("idx", i), "question": r["question"],
                     "gold": str(gold).strip().replace(",", "")})
    return rows


def prompt_for(port, question):
    p = post(port, "/apply-template", {"messages": [{"role": "user", "content": question + SUFFIX}]})["prompt"]
    if not p.rstrip().endswith("<think>"):
        raise RuntimeError("chat template does not open a thinking block; ends with: " + p[-80:])
    return p


def run_one(p, port, cap, budget):
    prompt = prompt_for(port, p["question"])
    limit = cap if budget < 0 else min(budget, cap)
    r1 = post(port, "/completion", {**SAMPLING, "prompt": prompt, "n_predict": limit, "stop": ["</think>"]})
    used, reasoning = r1["tokens_predicted"], r1["content"]
    closed_by_model = r1["stop_type"] == "word"
    forced = not closed_by_model
    answer, finish, total = "", "length", used
    if used < cap:
        cont = prompt + reasoning + ("</think>\n\n" if closed_by_model else FORCE)
        r2 = post(port, "/completion", {**SAMPLING, "prompt": cont, "n_predict": cap - used})
        answer = r2["content"]
        total = used + r2["tokens_predicted"]
        finish = "length" if r2["stop_type"] == "limit" else "stop"
    b = last_boxed(answer)
    v = num(b)
    ok = v is not None and abs(v - float(p["gold"])) < 1e-6
    return {"idx": p["idx"], "question": p["question"], "gold": p["gold"], "pred": b, "correct": ok,
            "finish": finish, "forced": forced, "think_budget": budget, "cap": cap,
            "tokens": total, "think_tokens": used, "reasoning": reasoning, "answer_text": answer}


if __name__ == "__main__":
    label, port = sys.argv[1], int(sys.argv[2])
    n, cap, budget = int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5])
    conc = int(sys.argv[6]) if len(sys.argv) > 6 else 4
    probs = load(os.environ.get("QS", DEFAULT_QS))
    random.Random(0).shuffle(probs)
    probs = probs[:n]
    os.makedirs(RESULTS, exist_ok=True)
    out = os.path.join(RESULTS, f"budget_{label}.jsonl")
    res = [json.loads(l) for l in open(out)] if os.path.exists(out) else []
    done = {r["idx"] for r in res}
    todo = [p for p in probs if p["idx"] not in done]
    t0 = time.time()
    with ThreadPoolExecutor(conc) as ex, open(out, "a") as f:
        for r in ex.map(lambda p: run_one(p, port, cap, budget), todo):
            res.append(r)
            f.write(json.dumps(r) + "\n")
            f.flush()
            print(r["idx"], r["finish"], r["tokens"], "forced" if r["forced"] else "",
                  "OK" if r["correct"] else "x", flush=True)
    report(res, label)
    print(f"minutes: {(time.time() - t0) / 60:.1f}")
