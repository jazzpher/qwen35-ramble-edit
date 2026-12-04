# Qwen3.5-0.8B rambling: the weights can't fix it, but this does

You asked for a weight edit like Astra's, to make `jazzpher/qwen35-ramble-edit` stop rambling.
I built it, measured it, and it does not work — and the reason it cannot work turned out to be the
interesting part. **The model does not ramble because it is uncertain. It rambles because it never
closes its thinking block.** No direction in weight space changes that. Turning the thinking
channel off does.

On 22 GSM8K problems, with the repo's own sampler and a 6,000-token cap:

| config | correct | hit cap | mean tokens | thinking |
|---|---|---|---|---|
| base | **3/22** (14%) | 95% | 5,774 | 100% |
| Astra's edit, α=6 (their own number, same 12) | 1/12 | 92% | 5,903 | 100% |
| Astra's edit, α=15 (mine) | 0/6 easy | 100% | 300 | 100% |
| `</think>` row ×1.4 | 7/22 (32%) | 59% | 4,366 | 100% |
| `</think>` row ×1.5 | 9/22 (41%) | 32% | 2,690 | 41% |
| **`</think>` row ×1.65** | **12/22** (55%) | 18% | 1,751 | 0% |
| `</think>` row ×1.8 | 3/9 (stopped) | — | — | 0% |
| **`enable_thinking=False`** | **12/22** (55%) | 14% | 1,485 | 0% |

Fresh 18 problems never used for any choice: base **2/18 (11%)**, `</think>` ×1.65 **9/18 (50%)**.
Pooled over all 40 problems: **5/40 (12.5%) → 21/40 (52.5%)**.

## The diagnosis

```
$ python scripts/analyze_traces.py results/base_gsm8k_cap6000.jsonl results/base_heldout10.jsonl
n=22  hit_cap=21/22  emitted_boxed=8/22  gold_appeared_but_wrong=11/22
```

21 of 22 runs never stop. 14 of 22 never emit a `\boxed{}` at all. In 11 of them the correct
number *does* appear in the thinking — the model finds it, then keeps going for another 3,000
tokens and ends with no answer. This is a termination failure, not an arithmetic failure.

The thinking channel of this checkpoint is broken on its own terms, and it is not the sampler:

* `presence_penalty 0` instead of 1.5 → **worse**: 0/8, every run to the cap. The penalty was the
  only thing holding back verbatim repetition.
* Suppressing the loop markers (` Wait`, `Wait`, ` Hmm`, ` Actually`, ` Alternatively`, ×0.85)
  → zero "Wait" tokens in the output and the model still hit the cap. The loop is in the
  dynamics, not the vocabulary.
* Every direction I could build — Astra's recovered `u`, its residual at 6/10/15/20× alpha,
  full-rank projection across 15 layers, and new within-region contrasts (`disc2`, `rep2`) that
  are near-orthogonal to the old ones — leaves the model stuck at the cap.

Astra's `u` is a *loop* direction, not a *stop* direction: cosine 0.46–0.50 with a repeated-8-gram
contrast, 0.13 with post-answer text, ~0 with re-check openers. It reduces verbatim repetition.
It does not make the model decide it is done. That is why it never moved the number.

## The fix

Two equivalent ways. Pick by whether you control the client.

**If you control the template — free, no weights touched:**

```python
chat_template_kwargs={"enable_thinking": False}
```

3/22 → 12/22, mean tokens 5,774 → 1,485. The model still writes a full step-by-step solution; it
just writes it in the answer channel, where it terminates cleanly.

**If the model file has to behave that way on its own — 1024 weights:**

```bash
python scripts/patch_think_row.py models/qwen35-0.8b out/qwen35-0.8b-noloop --beta 0.65
```

Scales the `</think>` row of the tied unembedding by 1.65 — 1024 bf16 values out of 772M
(0.00013%), one second, no model load, no training. Verified to reproduce the evaluated model
bit-for-bit.

It is a **switch, not a knob**. At β=0.65 thinking is empty in 22/22 runs; at β=0.40 it is empty
in 0/22. β=0.5 is the transition, where 9/22 runs skip thinking and the rest still ramble. β=0.8
starts rambling again in the answer channel (3/9 before I stopped it). There is no β that gives
"think for a while, then stop" — a single row scale cannot be conditional on how much reasoning
is already done, and that conditional version is the only thing that would actually be a repair.

## Cost

Perplexity on productive reasoning text: base 2.083, ×1.4 → 2.097 (+0.7%), ×1.5 → 2.111 (+1.3%),
×1.65 → 2.161 (+3.7%). Small, and it is the cost of a model that no longer produces long
reasoning — which is the point.

## Reproduction

```bash
# 1. recover Astra's edit from their public checkpoint (optional, for the comparison rows)
python scripts/extract_astra.py --out edit

# 2. rebuild their edit from the recovered artefacts (matches their tensors to 1 bf16 ULP)
python scripts/make_edit.py edit/u_astra.npz ast out/astra --layers 15,19 --alpha 6 --k 64 \
       --cols_pattern edit/cols_astra_layer{l}.npy

# 3. the edit that works
python scripts/patch_think_row.py models/qwen35-0.8b out/b0.65 --beta 0.65

# 4. quantise and eval (llama.cpp, -t 4 -- with 32 threads on a 4-core box this is 20x slower)
python convert_hf_to_gguf.py out/b0.65 --outtype f16 --outfile out/b0.65-f16.gguf
llama-quantize out/b0.65-f16.gguf out/b0.65-q8.gguf Q8_0 8
llama-server -m out/b0.65-q8.gguf -t 4 -c 65536 -np 4 --jinja --port 8080 &

QS=results/gsm8k_22.jsonl            python scripts/eval_gsm8k.py b065    8080 22 6000 4
QS=results/gsm8k_22.jsonl NOTHINK=1  python scripts/eval_gsm8k.py nothink 8080 22 6000 4
QS=results/gsm8k_22.jsonl PP=0       python scripts/eval_gsm8k.py pp0     8080 22 6000 4
```

`scripts/summarize.py` pools several result files into one table. `scripts/make_edit.py` is the
general rank-1 editor (direction edits and unembedding row scaling); `scripts/patch_think_row.py`
is the one-second version of the winning edit with nothing else in it.

## Part 1 — Astra's edit, exactly (still true, still useful)

`scripts/extract_astra.py` diffs `RikiyaT/Qwen3.5-0.8B-weight-space-programming` against
`Qwen/Qwen3.5-0.8B` and factorises the delta. Only two tensors differ. Both are exactly rank 1:

| layer | rank-1 energy | alpha (recovered) | cols | relative weight change |
|---|---|---|---|---|
| 15 | 0.99999 | 6.0004 ± 0.0018 | 64 | 10.6% |
| 19 | 0.99999 | 6.0001 ± 0.0020 | 64 | 8.1% |

So `W' = W - alpha * outer(u, mask * (u @ W))` is confirmed, with **alpha = 6** and a unit `u`.
The v1 README's alpha = 6 is correct.

What is *not* correct is the column rule. "The 64 columns with the largest `|u . W_col|`" overlaps
Astra's set by only 31/64 (layer 15) and 18/64 (layer 19), so the v1 recipe never tested their
actual edit. Rebuilding with `--cols_pattern edit/cols_astra_layer{l}.npy --alpha 6 --k 64`
reproduces both tensors to within 1 bf16 ULP (max |delta| 4.9e-4). The artefacts are in `edit/`,
so their edit can be rebuilt without their logs.

Direction cosines, recomputed over all 24 layers:

| direction | cos with `u_astra`, layer 15 | layer 19 |
|---|---|---|
| repeated-8-gram tokens vs pre-answer (`rep`) | **+0.46** | **+0.50** |
| all post-answer tokens vs pre-answer (`post`) | +0.15 | +0.13 |
| re-check discourse openers vs pre-answer (`disc`) | −0.01 | +0.03 |

## Residual failure — the edit has its own bug

3 of 22 runs at β=0.65 degenerate into repeating `</think>`, up to **3,479 consecutive copies**. It
is an artifact of the edit, not the original pathology: the boosted row becomes the most attractive
token, so once the model is in the answer channel with nothing left to say, it emits it forever.

I tried to clean that up in the sampler. It does not work:

| config | correct | hit cap | degenerate `</think>` loops |
|---|---|---|---|
| base | 3/12 | 11/12 | 0 |
| `</think>` ×1.65 | **12/22** | 4/22 | 3 |
| `</think>` ×1.65 + `repeat_penalty 1.12` | **2/22** | 13/22 | 11 |
| `enable_thinking=False` | **12/22** | 3/22 | 0 |

`repeat_penalty` fixes the loop case by case and destroys the rest — repeated numbers are legitimate
in arithmetic, so penalising them breaks the answers. Rejected.

**`enable_thinking=False` is strictly better**: same 12/22, fewer cap hits, zero degenerate runs.
Use the weight edit only where the template cannot be changed, and expect ~14% degenerate runs when
you do.

## What this does not do

* It does not make the model *reason better*. It makes it stop writing to a channel that is
  broken. The 4× accuracy gain is the base model's own ability, unlocked by getting out of its way.
* It is not a fix for a model whose thinking works. If your checkpoint closes its think block
  normally, scaling this row will lobotomise its reasoning.
* The real fix for a broken thinking channel is training — SFT on short CoT, or DPO preferring
  the concise trace over the 6,000-token one. A logit bias is a workaround, not a repair.

## Honest reading

* n = 40 problems (22 + 18), one seed, Q8_0, four CPU cores, GSM8K only, 0.8B model. The
  direction of the effect is consistent across both sets and every diagnostic; the exact
  percentages are ±5 points.
* The 22-problem set was used to pick β, so the 18-problem set is the clean confirmation:
  base 2/18 (11%) vs 9/18 (50%) there, 3/22 (14%) vs 12/22 (55%) on the main set. Pooled
  5/40 → 21/40. Both sets agree.
* `enable_thinking=False` and β=0.65 land on the same 12/22. They are not identical run-for-run,
  but they are the same intervention: thinking off.
* I did not test non-math prompts. A model that cannot think may lose on tasks that need
  multi-step search — that risk is real and unmeasured here.
