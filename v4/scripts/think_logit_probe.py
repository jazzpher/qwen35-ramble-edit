"""Teacher-forced probe of the </think> row: is the edit output-side only, and why is it a switch?

Question (PLAN.md §4.1). The patch multiplies row 248069 of the tied unembedding by 1+beta = 1.65,
so it is also the *input* embedding of `</think>`. Two measurements:

1. beta-identity. On a prompt that never contains `</think>` the two models see the same input
   embeddings, so their hidden states must be identical at every position and the patched logit
   must be exactly 1.65x the base logit. If that holds to rounding, the edit is a pure output-side
   multiply on such prompts and the "it also changes what the model reads" worry is bounded to
   prompts that actually contain the token.
2. rank profile. A multiply cannot change the sign of a logit, so the edit can only win where the
   base logit is already positive and 1.65x is enough to pass the runner-up. This records the base
   logit and the rank of `</think>` at a ladder of positions along real base traces, and the rank
   after the multiply. That is what makes "a switch, not a knob" concrete: if the token is already
   near the top at the first generated position, 1.65x wins immediately and the thinking block is
   empty before any reasoning happens.

No generation: one forward pass per trace per model, and full logits are materialised only for the
positions on the ladder.

usage: python think_logit_probe.py [n_traces] [max_tokens]
writes: results/think_logit.json
"""
import json, os, sys, torch
from transformers import AutoTokenizer, AutoModelForCausalLM

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..", "..")
RESULTS = os.path.join(HERE, "..", "results")
BASE = os.environ.get("MODEL", os.path.join(ROOT, "work", "base"))
EDIT = os.environ.get("EDIT", os.path.join(ROOT, "work", "b065"))
SUFFIX = "\nPlease reason step by step, and put your final answer within \\boxed{}."
THINK = 248069
SCALE = 1.65
LADDER = [0, 1, 2, 5, 10, 20, 50, 100, 200, 400, 800]

N = int(sys.argv[1]) if len(sys.argv) > 1 else 4
MAXT = int(sys.argv[2]) if len(sys.argv) > 2 else 900


def base_traces(n):
    rows = [json.loads(l) for l in open(os.path.join(RESULTS, "base_gsm8k_cap6000.jsonl"))]
    out = []
    for r in rows:
        text = (r.get("reasoning") or "") + (r.get("answer_text") or "")
        if len(text) > 400:
            out.append((r["question"], text))
        if len(out) >= n:
            break
    return out


def main():
    tok = AutoTokenizer.from_pretrained(BASE)
    base = AutoModelForCausalLM.from_pretrained(BASE, dtype=torch.bfloat16).eval()
    edit = AutoModelForCausalLM.from_pretrained(EDIT, dtype=torch.bfloat16).eval()
    Wb = base.get_output_embeddings().weight.detach().float()
    We = edit.get_output_embeddings().weight.detach().float()
    print(f"row norm base {Wb[THINK].norm():.4f} edit {We[THINK].norm():.4f} "
          f"ratio {(We[THINK].norm() / Wb[THINK].norm()):.4f}  tied={base.config.tie_word_embeddings}",
          flush=True)

    def hidden(m, ids):
        with torch.no_grad():
            return m.model(ids).last_hidden_state[0].float()   # (T, H), post-final-norm

    out = {"base": BASE, "edit": EDIT, "token": THINK, "scale": SCALE, "traces": [], "identity": []}

    for q, text in base_traces(N):
        prompt = tok.apply_chat_template([{"role": "user", "content": q + SUFFIX}],
                                         tokenize=False, add_generation_prompt=True,
                                         enable_thinking=True)
        pids = tok(prompt, add_special_tokens=False).input_ids
        tids = tok(text, add_special_tokens=False).input_ids[:MAXT]
        if len(tids) < 20:
            continue
        ids = torch.tensor([pids + tids])
        hb, he = hidden(base, ids), hidden(edit, ids)

        # --- 1. beta-identity over the generated span
        span = slice(len(pids) - 1, len(pids) + len(tids) - 1)
        lb = (hb[span] @ Wb[THINK]).tolist()
        le = (he[span] @ We[THINK]).tolist()
        pairs = [(a, b) for a, b in zip(lb, le) if abs(a) > 1e-2]
        ratios = [b / a for a, b in pairs]
        ident = {"n": len(ratios),
                 "ratio_mean": round(sum(ratios) / len(ratios), 5) if ratios else None,
                 "ratio_min": round(min(ratios), 5) if ratios else None,
                 "ratio_max": round(max(ratios), 5) if ratios else None}
        out["identity"].append(ident)

        # --- 2. rank ladder
        rec = {"tokens": len(tids), "positions": []}
        for p in LADDER:
            if p >= len(tids):
                break
            full = hb[len(pids) - 1 + p] @ Wb.T
            v = float(full[THINK])
            rank_b = int((full > full[THINK]).sum())
            after = full.clone()
            after[THINK] = full[THINK] * SCALE
            rank_a = int((after > after[THINK]).sum())
            rec["positions"].append({"p": p, "logit": round(v, 3), "rank_base": rank_b,
                                     "rank_after": rank_a,
                                     "top_base": tok.decode([int(full.argmax())])})
        out["traces"].append(rec)
        print("trace %dt: " % len(tids) + "  ".join(
            f"p{p['p']}:{p['logit']:+.1f}/r{p['rank_base']}->{p['rank_after']}" for p in rec["positions"]),
            flush=True)
        print(f"  identity ratio mean={ident['ratio_mean']} min={ident['ratio_min']} "
              f"max={ident['ratio_max']}", flush=True)

    ident_all = [i for i in out["identity"] if i["ratio_mean"]]
    first = [t["positions"][0] for t in out["traces"] if t["positions"]]
    late = [p for t in out["traces"] for p in t["positions"] if p["p"] >= 50]
    out["summary"] = {
        "n_traces": len(out["traces"]),
        "identity_ratio_mean": round(sum(i["ratio_mean"] for i in ident_all) / max(1, len(ident_all)), 5),
        "identity_ratio_min": min((i["ratio_min"] for i in ident_all), default=None),
        "identity_ratio_max": max((i["ratio_max"] for i in ident_all), default=None),
        "p0_mean_logit": round(sum(p["logit"] for p in first) / max(1, len(first)), 3),
        "p0_median_rank": sorted(p["rank_base"] for p in first)[len(first) // 2] if first else None,
        "p0_n_argmax_after": sum(p["rank_after"] == 0 for p in first),
        "late_median_rank": sorted(p["rank_base"] for p in late)[len(late) // 2] if late else None,
        "late_n_argmax_after": sum(p["rank_after"] == 0 for p in late),
        "late_n": len(late),
    }
    json.dump(out, open(os.path.join(RESULTS, "think_logit.json"), "w"), indent=1)
    print(json.dumps(out["summary"], indent=1))


if __name__ == "__main__":
    main()
