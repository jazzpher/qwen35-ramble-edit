"""Pool the arms of the v4 table onto the same 22 problems and print one comparable table.

The v4 numbers were produced by two different scoring rules and split across files (base is 12
main + 10 heldout). This joins everything on idx, so every column is the same 22 problems, and
prints completed-correct (the reply ended and its boxed number is right) next to the generous
count the old table quoted.

usage: python table22.py
"""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ci import wilson, completed_correct, mcnemar

HERE = os.path.dirname(os.path.abspath(__file__))
R = os.path.join(HERE, "..", "results")


def load(*names):
    rows = {}
    for n in names:
        for l in open(os.path.join(R, n)):
            r = json.loads(l)
            rows[r["idx"]] = r
    return rows


ARMS = [
    ("base", load("base_gsm8k_cap6000.jsonl", "base_heldout10.jsonl")),
    ("base + budget 1024", load("base_b1024_gsm8k.jsonl")),
    ("enable_thinking=False", load("base_nothink_c6k_gsm8k.jsonl")),
    ("</think> row x1.65", load("b065_c6k_gsm8k.jsonl")),
]

q = [json.loads(l)["idx"] for l in open(os.path.join(R, "gsm8k_22.jsonl"))]
print(f"{'arm':24s} {'n':>3s} {'completed':>10s} {'95% CI':>13s} {'generous':>9s} "
      f"{'hit cap':>8s} {'mean tok':>9s}")
tab = {}
for name, rows in ARMS:
    have = [rows[i] for i in q if i in rows]
    n = len(have)
    k = sum(completed_correct(r) for r in have)
    gen = sum(bool(r["correct"]) for r in have)
    lo, hi = wilson(k, n)
    cap = sum(r["finish"] == "length" for r in have)
    tok = sum(r["tokens"] for r in have) / n
    tab[name] = {i: completed_correct(rows[i]) for i in q if i in rows}
    print(f"{name:24s} {n:3d} {k:5d}/{n:<4d} {100 * k / n:5.1f}% "
          f"{100 * lo:5.1f}-{100 * hi:5.1f} {gen:5d}/{n:<3d} {cap:4d}/{n:<3d} {tok:9.0f}")

print()
pairs = [("base", "base + budget 1024"), ("base + budget 1024", "enable_thinking=False"),
         ("base + budget 1024", "</think> row x1.65"), ("enable_thinking=False", "</think> row x1.65")]
for a, b in pairs:
    idx = [i for i in q if i in tab[a] and i in tab[b]]
    only_a = sum(tab[a][i] and not tab[b][i] for i in idx)
    only_b = sum(tab[b][i] and not tab[a][i] for i in idx)
    print(f"{a} vs {b}: n={len(idx)} only-A={only_a} only-B={only_b} McNemar p={mcnemar(only_a, only_b):.4f}")

# where does the budget arm still fail?
bud = ARMS[1][1]
capped = [i for i in q if bud.get(i, {}).get("finish") == "length"]
print(f"\nbudget arm still hit the cap on {len(capped)}/22: {capped}")
print("those items, base/nothink/b065 correct:",
      [(i, completed_correct(ARMS[0][1][i]) if i in ARMS[0][1] else None,
        completed_correct(ARMS[2][1][i]), completed_correct(ARMS[3][1][i])) for i in capped])
