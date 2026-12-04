"""Build the non-math probe set: 18 BBH items (3 tasks x 6) + 6 open-ended chat prompts.

BBH is downloaded from the public repo; we keep the first 6 items of each task so the set is
fixed and reproducible. Each row is {idx, kind, question, gold} where `gold` is normalised
(option letter, or "yes"/"no") and None for the chat rows.

usage: python make_probe.py <bbh_dir> <out.jsonl>
"""
import json, os, sys

BBH = sys.argv[1] if len(sys.argv) > 1 else "/tmp/BIG-Bench-Hard-main/bbh"
OUT = sys.argv[2] if len(sys.argv) > 2 else "results/probe.jsonl"
N = 6

MC = {
    "date_understanding": "Answer with the option letter in \\boxed{}.",
    "logical_deduction_three_objects": "Answer with the option letter in \\boxed{}.",
}
YN = {"navigate": "Answer Yes or No in \\boxed{}."}

CHAT = [
    "Write a haiku about the sea.",
    "List three uses for a paperclip.",
    "Explain in two sentences why the sky is blue.",
    "Give me one short paragraph about a robot who learns to garden.",
    "What is the capital of Australia? Answer in one word.",
    "Summarise the plot of Romeo and Juliet in three sentences.",
]

rows, i = [], 0
for task, hint in {**MC, **YN}.items():
    ex = json.load(open(os.path.join(BBH, task + ".json")))["examples"][:N]
    for e in ex:
        q = e["input"].rstrip() + "\n" + hint
        gold = e["target"].strip()
        if task in MC:
            gold = gold.strip("()").strip().upper()
        else:
            gold = gold.strip().lower()
        rows.append({"idx": i, "kind": task, "question": q, "gold": gold})
        i += 1

for c in CHAT:
    rows.append({"idx": i, "kind": "chat", "question": c, "gold": None})
    i += 1

os.makedirs(os.path.dirname(OUT) or ".", exist_ok=True)
with open(OUT, "w") as f:
    for r in rows:
        f.write(json.dumps(r) + "\n")
print(f"wrote {OUT}: {len(rows)} rows, {len({r['kind'] for r in rows})} kinds")
