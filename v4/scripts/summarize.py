import json, sys, glob, os
rows=[]
for f in sys.argv[1:]:
    if not os.path.exists(f): continue
    rs=[json.loads(l) for l in open(f)]
    cap = json.load(open(f.replace("_gsm8k.jsonl","_summary.json")))["cap"] if os.path.exists(f.replace("_gsm8k.jsonl","_summary.json")) else 6000
    rows.append((os.path.basename(f).replace("_gsm8k.jsonl",""), rs, cap))
print(f"{'label':22} {'n':>3} {'corr':>5} {'cap':>5} {'mean_tok':>8}")
for lab, rs, cap in rows:
    n=len(rs); c=sum(r["correct"] for r in rs); hc=sum(r["finish"]=="length" for r in rs)
    mt=sum(r["tokens"] for r in rs)/max(n,1)
    print(f"{lab:22} {n:>3} {c:>5} {hc/n if n else 0:>5.2f} {mt:>8.0f}")
