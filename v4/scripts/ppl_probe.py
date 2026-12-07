"""Cheap teacher-forced probe: how much does the model like its own rambling?

Two text files are scored with llama-perplexity:
  productive.txt : the reasoning before the correct answer first appears
  ramble.txt     : the reasoning after it (where the model second-guesses itself)
A model that has stopped wanting to ramble assigns relatively less probability to ramble.txt.
Reported: PPL_prod, PPL_ramble, and ratio = PPL_ramble / PPL_prod  (lower = less rambling).
Teacher-forced, so no long generation; ~20 s per model.

usage: python ppl_probe.py <gguf> <label>
"""
import json, os, re, subprocess, sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
RESULTS = os.path.join(ROOT, "v4", "results")
MODELS = os.environ.get("MODELS", os.path.join(ROOT, "work"))

LAB = sys.argv[2]
GG = sys.argv[1]
D = os.path.join(ROOT, "work", "ppl")
os.makedirs(D, exist_ok=True)
prod_f, ram_f = f"{D}/productive.txt", f"{D}/ramble.txt"
if not os.path.exists(prod_f):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(os.path.join(MODELS, "base"))
    rows = [json.loads(l) for l in open(os.path.join(RESULTS, "base_gsm8k_cap6000.jsonl"))]
    P, R = [], []
    for r in rows:
        g = str(r["gold"]).replace(",", "")
        if len(g) < 2: continue
        m = re.search(r"(?<![\d.])" + re.escape(g) + r"(?![\d])", r["reasoning"])
        if not m: continue
        # tokenise to a fixed 700-token budget on each side so neither side dominates
        pre = tok(r["reasoning"][:m.start()], add_special_tokens=False).input_ids[-700:]
        post = tok(r["reasoning"][m.end():], add_special_tokens=False).input_ids[:700]
        P.append(tok.decode(pre)); R.append(tok.decode(post))
    open(prod_f, "w").write("\n\n".join(P))
    open(ram_f, "w").write("\n\n".join(R))

def ppl(f):
    r = subprocess.run([os.environ.get("LLAMA_BIN", "llama-perplexity"), "-m", GG, "-f", f, "-t", "4",
                        "-c", "1024", "--chunks", "3", "-ngl", "0"], capture_output=True, text=True)
    m = re.findall(r"Final estimate: PPL = ([\d.]+)", r.stdout + r.stderr)
    return float(m[-1]) if m else None

p = ppl(prod_f); q = ppl(ram_f)
s = {"label": LAB, "ppl_productive": p, "ppl_ramble": q,
     "ratio": round(q / p, 4) if p and q else None}
os.makedirs(RESULTS, exist_ok=True)
json.dump(s, open(os.path.join(RESULTS, f"ppl_{LAB}.json"), "w"), indent=1)
print(json.dumps(s))
