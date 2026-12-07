"""Accuracy with 95% Wilson intervals, from eval jsonl files (eval_gsm8k.py, eval_budget.py).

usage: python ci.py results/<file>.jsonl [...]

Headline = completed_correct: the reply ended (finish == stop) and its boxed number is right.
Hitting the cap is never counted as correct.

Cap sweep: a run with no forcing (think_budget -1) has, for every cap c, an exact answer: it is the
same token stream cut at c, so completed_correct(c) = completed-correct answers with tokens <= c.
Only printed for runs that record their cap and never forced a close.
"""
import json, math, sys

Z = 1.96
CAPS = [2000, 4000, 6000, 8000, 12000, 16000, 24000, 32000]


def wilson(k, n):
    if n == 0:
        return 0.0, 0.0
    p, z2 = k / n, Z * Z
    centre = (p + z2 / (2 * n)) / (1 + z2 / n)
    half = Z * math.sqrt(p * (1 - p) / n + z2 / (4 * n * n)) / (1 + z2 / n)
    return max(0.0, centre - half), min(1.0, centre + half)


def completed_correct(r):
    return bool(r["correct"]) and r["finish"] == "stop"


def report(rows, label=""):
    n = len(rows)
    if not n:
        print(f"{label}: no rows")
        return
    k = sum(completed_correct(r) for r in rows)
    lo, hi = wilson(k, n)
    closed = sum(bool(r.get("answer_text")) for r in rows)
    capped = sum(r["finish"] == "length" for r in rows)
    forced = sum(bool(r.get("forced")) for r in rows)
    mean_tok = sum(r["tokens"] for r in rows) / n
    print(f"{label}: n={n} completed_correct={k}/{n} = {100 * k / n:.1f}% "
          f"(95% CI {100 * lo:.1f}-{100 * hi:.1f})")
    print(f"  closed thinking={closed}/{n} hit cap={capped}/{n} forced close={forced}/{n} "
          f"mean tokens={mean_tok:.0f}")
    run_cap = max((r.get("cap", 0) for r in rows), default=0)
    if run_cap and not any(r.get("forced") for r in rows):
        sweep = [f"{c}:{sum(completed_correct(r) and r['tokens'] <= c for r in rows)}"
                 for c in CAPS if c <= run_cap]
        print("  cap sweep (completed_correct at cap): " + "  ".join(sweep))


if __name__ == "__main__":
    # usage: python ci.py <file.jsonl> [...]            one report per file
    #        python ci.py --pool <file.jsonl> [...]     one report over all rows (e.g. several seeds)
    args = sys.argv[1:]
    pool = "--pool" in args
    files = [a for a in args if a != "--pool"]
    if pool:
        rows = [json.loads(l) for f in files for l in open(f)]
        report(rows, "pooled: " + ", ".join(files))
    else:
        for path in files:
            report([json.loads(l) for l in open(path)], path)
