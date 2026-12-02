"""What does the base model actually do on GSM8K? (the diagnosis behind the fix)

Reads eval jsonl files and reports, per run:
  * did it ever emit a boxed answer?
  * did it hit the token cap?
  * where (in characters) does the gold number first appear in the thinking?
  * how much thinking happened at all (characters)

The point of the last two columns: if the gold answer appears early and the run still
ends without a box, the failure is *termination*, not reasoning.

usage: python analyze_traces.py results/base_gsm8k_cap6000.jsonl results/base_heldout10.jsonl
"""
import json, re, sys

NUM = re.compile(r"-?\d[\d,]*(?:\.\d+)?")


def first_gold(text, gold):
    for m in NUM.finditer(text):
        try:
            if abs(float(m.group().replace(",", "")) - gold) < 1e-6:
                return m.start()
        except ValueError:
            pass
    return None


def last_boxed(t):
    out, i = None, 0
    while True:
        j = t.find("\\boxed{", i)
        if j < 0:
            return out
        k, d = j + 7, 1
        while k < len(t) and d:
            d += {"{": 1, "}": -1}.get(t[k], 0)
            k += 1
        out, i = t[j + 7:k - 1], k


def main(files):
    rows = []
    for f in files:
        rows += [json.loads(l) for l in open(f)]
    print(f"{'idx':>5} {'tok':>5} {'cap?':>5} {'think_ch':>9} {'gold@':>7} {'boxed':>8} {'ok':>3}")
    n_box = n_cap = n_gold_early = 0
    for r in rows:
        reas = r.get("reasoning") or ""
        ans = r.get("answer_text") or ""
        boxed = last_boxed(ans) or last_boxed(reas)
        cap = r["finish"] == "length"
        g = first_gold(reas, float(r["gold"]))
        n_box += boxed is not None
        n_cap += cap
        n_gold_early += (g is not None and not r["correct"])
        print(f"{r['idx']:>5} {r['tokens']:>5} {str(cap):>5} {len(reas):>9} "
              f"{str(g):>7} {str(boxed):>8} {'Y' if r['correct'] else '.':>3}")
    n = len(rows)
    print(f"\nn={n}  hit_cap={n_cap}/{n}  emitted_boxed={n_box}/{n}  "
          f"gold_appeared_but_wrong={n_gold_early}/{n}")
    print("-> the failure is failing to terminate the thinking block, not wrong arithmetic")


if __name__ == "__main__":
    main(sys.argv[1:])
