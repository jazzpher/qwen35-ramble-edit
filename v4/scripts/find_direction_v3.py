"""Forward-only direction extraction for the "keep talking" behaviour in Qwen3.5-0.8B.

Backprop through this model's reference linear-attention fallback needs more memory than
the sandbox allows (O(T^2)-ish saved tensors), so the directions are difference-in-means
over labelled token positions, computed for all 24 layers from one no_grad forward pass.

Label sets (all restricted to the model's own reasoning text, teacher-forced):
  post   : positions 40+ chars after the gold answer first appears
  pre    : positions before the gold answer first appears            ("productive")
  disc   : post positions whose NEXT token starts a re-checking discourse marker
           (Wait / Let's / Is / But / However / Hmm / Maybe / Check / ...)
           -> this is the actual "I have the answer but I am about to keep talking" state
  rep    : positions inside a repeated 8-gram (the repo's loop label)

Directions written to the npz (per layer l):
  disc_l  = mean(h|disc) - mean(h|pre)
  post_l  = mean(h|post) - mean(h|pre)
  rep_l   = mean(h|rep)  - mean(h|pre)
  state_l = mean(h|disc)                       (raw state, for ablation tests)

usage: python find_u2.py --out u2.npz
"""
import argparse, json, os, re, numpy as np, torch
from transformers import AutoTokenizer, AutoModelForCausalLM

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
RESULTS = os.path.join(ROOT, "v4", "results")
MODELS = os.environ.get("MODELS", os.path.join(ROOT, "work"))

ap = argparse.ArgumentParser()
ap.add_argument("--out", default=os.path.join(ROOT, "work", "u2.npz"))
ap.add_argument("--maxtok", type=int, default=1500)
ap.add_argument("--base", default=os.path.join(MODELS, "base"))
ap.add_argument("--data", default=os.path.join(RESULTS, "base_gsm8k_cap6000.jsonl"))
ap.add_argument("--maxpos", type=int, default=300)
a = ap.parse_args()
torch.set_num_threads(4)

DISC = {"Wait", "Let's", "Hmm", "Alternatively", "Actually", "However", "Maybe", "Could",
        "Is", "But", "Also", "Check", "Now", "Next", "What", "Does", "If", "Are", "Can",
        "Would", "Should", "Yet", "Still", "Or", "Then", "Another", "One", "Note", "Right",
        "Yes", "No", "And", "Let", "To", "We", "It", "There", "First", "Second", "Third"}

tok = AutoTokenizer.from_pretrained(a.base)
m = AutoModelForCausalLM.from_pretrained(a.base, dtype=torch.bfloat16, attn_implementation="sdpa").eval()
TC = getattr(m.config, "text_config", m.config)
NL, H = TC.num_hidden_layers, TC.hidden_size

rows = [json.loads(l) for l in open(a.data)]
p = os.path.join(ROOT, "work", "extra_gen.jsonl")
if os.path.exists(p):
    rows += [json.loads(l) for l in open(p) if l.strip()]

CLS = ["post", "pre", "disc", "rep"]
S = {c: np.zeros((NL, H), np.float64) for c in CLS}
N = {c: np.zeros(NL, np.int64) for c in CLS}
used = 0

for r in rows:
    reas = r.get("reasoning") or ""
    if len(reas) < 600: continue
    gold = str(r["gold"]).replace(",", "")
    if len(gold) < 2: continue
    gm = re.search(r"(?<![\d.])" + re.escape(gold) + r"(?![\d])", reas)
    if gm is None: continue
    prompt = tok.apply_chat_template(
        [{"role": "user", "content": r["question"] + "\nPlease reason step by step, and put your final answer within \\boxed{}."}],
        tokenize=False, add_generation_prompt=True, enable_thinking=True)
    p_ids = tok(prompt, add_special_tokens=False).input_ids
    g = tok(reas, add_special_tokens=False, return_offsets_mapping=True)
    g_ids = g.input_ids[:a.maxtok]; offs = g.offset_mapping[:a.maxtok]
    if len(g_ids) < 300: continue
    # word index per character, so we can test "next token starts a discourse marker"
    words = [(mm.start(), mm.end(), mm.group()) for mm in re.finditer(r"\S+", reas)]
    word_start = {s: w for s, e, w in words}
    seen = set(); rep_char = np.zeros(len(reas) + 1, bool)
    for i in range(7, len(words)):
        gr = tuple(w for _, _, w in words[i - 7:i + 1])
        if gr in seen: rep_char[words[i][0]] = True
        seen.add(gr)

    post = np.array([s >= gm.end() + 40 for s, e in offs])
    pre = np.array([e <= gm.start() for s, e in offs])
    rep = np.array([rep_char[s:e + 1].any() if e > s else False for s, e in offs])
    disc = np.zeros(len(g_ids), bool)
    starts = np.array(sorted(word_start)) if word_start else np.zeros(0, int)
    for i in range(len(g_ids)):
        if not post[i]: continue
        s, e = offs[i]
        k = np.searchsorted(starts, s)
        if k < len(starts) and starts[k] < max(e, s + 1):
            if word_start[int(starts[k])].strip(".,*$()[]:;\"'") in DISC: disc[i] = True
    idx = {c: np.flatnonzero(v) for c, v in [("post", post), ("pre", pre), ("disc", disc), ("rep", rep)]}
    for c in idx:
        if len(idx[c]) > a.maxpos:
            idx[c] = idx[c][np.linspace(0, len(idx[c]) - 1, a.maxpos).astype(int)]
    if len(idx["disc"]) < 10 or len(idx["pre"]) < 20:
        print(r["idx"], "skip disc", len(idx["disc"]), flush=True); continue
    ids = torch.tensor([p_ids + g_ids]); off = len(p_ids)
    keep = torch.from_numpy(np.unique(np.concatenate([off + v for v in idx.values()])))
    with torch.no_grad():
        o = m(input_ids=ids, output_hidden_states=True, logits_to_keep=keep, use_cache=False)
    for l in range(NL):
        h = o.hidden_states[l + 1][0, off:].float()
        for c in CLS:
            v = idx[c]
            if len(v) == 0: continue
            S[c][l] += h[v].sum(0).double().numpy(); N[c][l] += len(v)
    used += 1
    del o
    print(r["idx"], "tok", len(g_ids), {c: len(idx[c]) for c in CLS}, flush=True)

print("texts used", used)
out = {"n_texts": used}
for c in CLS:
    for l in range(NL):
        out[f"raw_{c}_{l}"] = (S[c][l] / max(N[c][l], 1)).astype(np.float32)
        out[f"n_{c}_{l}"] = np.int64(N[c][l])
for l in range(NL):
    pre = S["pre"][l] / max(N["pre"][l], 1)
    for c in ["post", "disc", "rep"]:
        d = S[c][l] / max(N[c][l], 1) - pre
        n = np.linalg.norm(d)
        out[f"{c}_{l}"] = (d / (n + 1e-12)).astype(np.float32)
        out[f"{c}norm_{l}"] = np.float32(n)
    st = S["disc"][l] / max(N["disc"][l], 1)
    out[f"state_{l}"] = (st / (np.linalg.norm(st) + 1e-12)).astype(np.float32)
np.savez(a.out, **out)
print("saved", a.out)
