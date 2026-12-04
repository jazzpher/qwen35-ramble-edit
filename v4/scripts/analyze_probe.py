"""Pool probe arms into one table.

usage: python analyze_probe.py results/base_p3k_probe.jsonl results/nothink_p3k_probe.jsonl ...
"""
import json, sys
from collections import defaultdict

KIND_ORDER = ["date_understanding", "logical_deduction_three_objects", "navigate", "chat"]
SHORT = {"date_understanding": "date", "logical_deduction_three_objects": "logic3",
         "navigate": "navigate", "chat": "chat"}

def load(path):
    return [json.loads(l) for l in open(path)]

arms = [(p.split("/")[-1].replace("_probe.jsonl", ""), load(p)) for p in sys.argv[1:]]

print(f'{"arm":14s} {"kind":7s} {"n":>2s} {"correct":>8s} {"hit_cap":>8s} {"closed":>7s} {"mean_tok":>9s}')
for name, rows in arms:
    by = defaultdict(list)
    for r in rows: by[r["kind"]].append(r)
    for k in KIND_ORDER:
        g = by.get(k)
        if not g: continue
        n = len(g)
        cor = [r["correct"] for r in g if r["correct"] is not None]
        print(f'{name:14s} {SHORT[k]:7s} {n:2d} '
              f'{(f"{sum(cor)}/{len(cor)}" if cor else "-"):>8s} '
              f'{sum(r["finish"]=="length" for r in g)/n:8.2f} '
              f'{sum(r["n_think_close"]>0 for r in g)/n:7.2f} '
              f'{sum(r["tokens"] for r in g)/n:9.0f}')
    allc = [r["correct"] for r in rows if r["correct"] is not None]
    print(f'{name:14s} {"ALL":7s} {len(rows):2d} '
          f'{(f"{sum(allc)}/{len(allc)}" if allc else "-"):>8s} '
          f'{sum(r["finish"]=="length" for r in rows)/len(rows):8.2f} '
          f'{sum(r["n_think_close"]>0 for r in rows)/len(rows):7.2f} '
          f'{sum(r["tokens"] for r in rows)/len(rows):9.0f}')
    print()
