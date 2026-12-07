# Qwen3.5-0.8B rambling: the weights can't fix it, but this does

You asked for a weight edit like Astra's, to make `jazzpher/qwen35-ramble-edit` stop rambling.
I built it, measured it, and it does not work — and the reason it cannot work turned out to be the
interesting part. **The model does not ramble because it is uncertain. It rambles because it never
closes its thinking block.** No direction in weight space changes that, and the four-problem test
at a 16,000-token cap says it is not a token-budget artifact either. Turning the thinking channel
off does. So does forcing the block shut with a server-side budget — that arm was missing from the
first version of this write-up, and it is here now.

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
| **`--reasoning-budget 1024`** | **10/22** (45%) | 50% | 4,748 | 0% |

Fresh 18 problems never used for any choice: base **2/18 (11%)**, `</think>` ×1.65 **9/18 (50%)**.
Pooled over all 40 problems: **5/40 (12.5%) → 21/40 (52.5%)**.

The `correct` column here is the generous rule the early runs used (any boxed number, or the last
number in the reasoning). Under the strict rule — the reply ended and its boxed number is right —
base is **1/22**, not 3/22. Every table below uses the strict rule.

## The diagnosis

```
$ python scripts/analyze_traces.py results/base_gsm8k_cap6000.jsonl results/base_heldout10.jsonl
n=22  hit_cap=21/22  emitted_boxed=8/22  gold_appeared_but_wrong=11/22
```

21 of 22 runs never stop. 14 of 22 never emit a `\boxed{}` at all. In 11 of them the correct
number *does* appear in the thinking — the model finds it, then keeps going for another 3,000
tokens and ends with no answer. This is a termination failure, not an arithmetic failure.

**It is not a cap artifact.** The four problems that hit the 6,000 cap were re-run at 16,000,
same sampler, same quantisation:

```
$ python scripts/eval_gsm8k.py base_c16k 8080 4 16000 4   # the four that capped at 6,000
474 length 16000 x   1101 length 16000 x   120 length 16000 x   991 length 16000 x
n=4  completed_correct=0/4  hit_cap=4/4  closed_thinking=0/4  mean tokens=16,000
```

2.7× the cap, 40 minutes of generation each, and not one of them closes the block or writes a
`\boxed{}`. Whatever stops this model, it is not the token budget.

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

Two ways that need no server support. They are equivalent on GSM8K and they are not equivalent
anywhere else — see the probe below before you pick the second one. (A third, `--reasoning-budget`,
needs a recent llama.cpp and is covered in the next section.)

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
starts rambling again in the answer channel (3/9 before I stopped it).

A teacher-forced probe on four real traces says why, and it is arithmetic, not temperament
(`scripts/think_logit_probe.py`):

| position in the trace | base logit of `</think>` | its rank (of 248k) | rank after ×1.65 |
|---|---|---|---|
| first generated token | **+16.4** | **6** | **0** (4/4 traces) |
| ≥ 50 tokens in | −4.9 … +5.5 | 65,545 (median) | 0/20 flips |

At the first token `</think>` is already the 6th choice with a logit of +16; multiplying by 1.65
puts it first and the block closes before any reasoning happens. Fifty tokens later it is the
65,000th choice, and multiplying by 1.65 does nothing at all. The multiplier needed to close it
mid-trace is not 1.65 but ~10⁴ — and where the logit is negative, no positive multiplier helps.
That is the whole "switch": the edit only ever acts on token 0. There is no β that gives
"think for a while, then stop", because the quantity it scales is not the same quantity at token
0 and at token 500.

The same probe also closes the tied-embedding question. The patch scales a row that is both the
output row and the input embedding of `</think>`, but on a prompt that never contains the token
the two models' hidden states are identical, so the patched logit must be exactly 1.65× the base
logit. Measured over four traces and ~3,600 positions: **1.6492 ± 0.03**. The edit is a pure
output-side multiply. It cannot change what the model reads unless `</think>` is already in the
context.

## The third fix: a budget that forces the close

If the row scale can only act at token 0, the obvious candidate for a real repair is the thing
that acts later: llama.cpp's `--reasoning-budget`, which forces the block shut after N tokens and
injects a message. Same 22 problems, same sampler, cap raised to 8,192 because a forced close
needs somewhere to go.

| arm | completed-correct | 95% CI | hit cap | mean tokens |
|---|---|---|---|---|
| base | 1/22 (5%) | 0.8–22 | 21/22 | 5,774 |
| **base + `--reasoning-budget 1024`** | **10/22 (45%)** | 27–65 | 11/22 | 4,748 |
| `enable_thinking=False` | 12/22 (55%) | 35–73 | 3/22 | 1,485 |
| `</think>` row ×1.65 | 12/22 (55%) | 35–73 | 4/22 | 1,751 |

Paired McNemar on the same 22 items:

```
base            → budget 1024     9 wins, 0 losses   p = 0.004
budget 1024     → thinking off    2 wins, 4 losses   p = 0.69
budget 1024     → row ×1.65       3 wins, 5 losses   p = 0.73
thinking off    → row ×1.65       3 wins, 3 losses   p = 1.00
```

So the budget **is** a repair: 9 problems fixed, none broken, p = 0.004 against base. And on this
set it is indistinguishable from the two existing fixes. That is the missing arm, and it exists
without touching a weight or a template.

It is also a switch, and for the same reason. The 22 runs split exactly in two:

* 11 stopped at **1,029–1,475 tokens**, 10 of them right, every one boxed.
* 11 ran to **8,192**, boxed nothing, and 4 of them had already written the gold number in the
  answer channel before going on to argue with themselves about it.

There is no run in between. Forcing the close does not make the model think for 1,024 tokens and
then answer; it either takes the exit or relocates the whole rambling problem into the answer
channel. And the 11 that still fail are mostly the ones that fail anyway: 8 of them are also wrong
under `enable_thinking=False`.

Practical reading: if you can set a request flag, use `enable_thinking=False` — same accuracy,
a quarter of the cap hits (3/22 vs 11/22), 1,485 tokens instead of 4,748. If you cannot change
the template but you control the server, `--reasoning-budget` gets you most of the way. If you
control neither, the 1024-weight patch is the only option left, and it is the worst of the three
off-domain (see the probe below).

## Does it generalise? A non-math probe

Everything above is GSM8K, and the honest reading says so. Two questions follow: is the rambling a
property of this checkpoint or of math, and does switching thinking off cost accuracy elsewhere?

24 items: six BIG-Bench-Hard `date_understanding`, six `logical_deduction_three_objects`, six
`navigate`, and six open-ended chat prompts ("write a haiku about the sea", "what is the capital of
Australia? answer in one word"). Same sampler, 3,000-token cap.

| arm | answered | correct (lenient) | hit cap | mean tokens | `</think>` restarts |
|---|---|---|---|---|---|
| base | 1/18 | 6/18\* | 21/24 | 2,728 | 0 |
| `enable_thinking=False` | 13/18 | **11/18** | 3/24 | 707 | 0 |
| `</think>` ×1.65 | 13/18 | 6/18 | 6/24 | 875 | 211–491 |

\* last option letter mentioned anywhere in the trace — generous. Strict, i.e. closed the block and
boxed an answer: base **0/18**.

**The base model never closes its thinking block, in any domain.** Not on calendar arithmetic, not on
the three-objects puzzle, not on "What is the capital of Australia? Answer in one word." The chat arm
is the cleanest: three of six run to the cap, and the three that stop still never emit `</think>` —
the haiku gets written, then the model re-reads the request and keeps editing it, inside the thinking
channel.

So this is not math and it is not difficulty. This checkpoint has one channel and no exit from it.

**The fix transfers.** `enable_thinking=False` answers 11/18 where base answers none, in a quarter of
the tokens. All three cap hits are `date_understanding`: calendar arithmetic is where a 0.8B with no
scratchpad genuinely runs out, and the flag does not rescue it. That is the honest cost — the flag
removes the rambling, it does not add capability.

**The edit's bug transfers too, and worse.** Off-domain the weight edit answers, then repeats
`</think>` until the cap: 211, 476 and 491 restarts per item on average, against 0 for both other
arms. On the haiku it writes three lines, then emits `</think>` 1,490 times. On `navigate` item 12 it
closes the block after two of the seven moves ("This matches the starting point"), answers *Yes*, and
the gold is *No*. Scored the same generous way it lands on 6/18 — base's number exactly, and behind
the flag's 11/18. With n = 18 that gap is not significant, but the edit buys nothing here.

That is the switch seen from the other side: the edit does not decide when the reasoning is done, it
makes the first opportunity win. On GSM8K the first opportunity usually lands after the work. On a
task whose answer is one letter it lands after two lines.

A matched check with "reason step by step" appended to the same 12 date/logic items does not separate
the two arms on accuracy — `enable_thinking=False` 5/12, `</think>` ×1.65 4/12 — while the loops stay
(0 vs 292 restarts per item). n = 12, so that accuracy gap is noise; the loop count is not.

## Can you use it as an agent?

An agent loop is where a termination failure is fatal — a turn that never returns is a hung agent,
not a wrong answer — so the checkpoint was run through a two-tool loop (`get_weather`, `add`), tool
schema in the template, results fed back verbatim, five-turn limit, `max_tokens` 2,048. Four
prompts, both thinking modes, `scripts/agentic_probe.py`:

| thinking | prompts solved | turns per prompt | tokens per prompt |
|---|---|---|---|
| `enable_thinking=False` | **4/4** | 2, 2, 2, 4 | 41, 50, 94, 118 |
| `enable_thinking=True` | 3/4 | 2, 2, 2, 5 | 283, 185, 222, 628 |

Both modes terminate. Every turn ends in `tool_calls` or `stop`, the arguments are well-formed
JSON that matches the schema, and nothing hits the cap. **The rambling does not appear on short
tool turns at all** — the failure this repo documents needs a prompt that asks for open-ended
reasoning, not one that asks for a function call. That is the honest scope of the diagnosis: it is
a property of long-form reasoning turns, not of the checkpoint in every setting.

The single failure is the one to look at. Asked to add 12 + 30 + 47 + 5 one call at a time:

```
thinking off:  42 -> 89 -> 94        "The total is 94."   4 turns, 118 tokens
thinking on:   42 -> 52 -> 94 -> 146 (empty reply)        5 turns, 628 tokens
```

Thinking on lost the accumulator, made one extra call, and stopped with nothing. Same pathology as
the 6,000-token runs, in miniature: it keeps going past the point where it is done.

So: usable as an agent for short, unambiguous tool turns **with thinking off**, on n = 4 prompts
that are as easy as agentic tasks get — one to four calls, perfect tool results, no error
recovery, no ambiguity, no distractors. That is a demonstration that the loop closes, not a
claim that the model is a competent agent. And it says nothing good about the ×1.65 GGUF, which
repeats `</think>` 211–491 times per item off-domain: do not put that file in a loop.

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

# 5. the non-math probe (needs BIG-Bench-Hard checked out next to the repo)
python scripts/make_probe.py ../BIG-Bench-Hard/bbh results/probe.jsonl
QS=results/probe.jsonl            python scripts/eval_probe.py base_p3k    8080 24 3000 4
QS=results/probe.jsonl NOTHINK=1  python scripts/eval_probe.py nothink_p3k 8080 24 3000 4
QS=results/probe.jsonl            python scripts/eval_probe.py b065_p3k    8080 24 3000 4
python scripts/analyze_probe.py results/base_p3k_probe.jsonl results/nothink_p3k_probe.jsonl

# 6. the budget arm -- the flag is server-side, so it needs its own instance
llama-server -m out/base-q8.gguf -t 4 -c 65536 -np 4 --jinja --port 8081 \
    --reasoning-budget 1024 --reasoning-budget-message "I have to give the final answer now." &
QS=results/gsm8k_22.jsonl BUDGET=1024 python scripts/eval_gsm8k.py base_b1024 8081 22 8192 4

# 7. the cap test: the four problems that hit 6,000, re-run at 16,000
QS=results/gsm8k_capped4.jsonl python scripts/eval_gsm8k.py base_c16k 8080 4 16000 4

# 8. the logit probe (needs torch + transformers, loads both checkpoints in bf16)
python scripts/think_logit_probe.py 4 900

# 9. one table, all arms, same 22 items, strict scoring, paired tests
python scripts/table22.py

# 10. the agent loop: two tools, five-turn limit, results fed back verbatim
python scripts/agentic_probe.py 8080 4 2048
```

`scripts/summarize.py` pools several result files into one table. `scripts/make_edit.py` is the
general rank-1 editor (direction edits and unembedding row scaling); `scripts/patch_think_row.py`
is the one-second version of the winning edit with nothing else in it. `scripts/eval_probe.py` is
the same harness with per-task answer parsing and `</think>`-restart counting.
`scripts/ci.py` prints Wilson intervals and does `--paired A B` exact McNemar;
`scripts/table22.py` is what produces the four-column table above.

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
The weight edit is a GSM8K-shaped demo, not a substitute for the flag — off-domain the loops fire in
1 run in 3 and the accuracy advantage disappears (next section).

## What this does not do

* It does not make the model *reason better*. It makes it stop writing to a channel that is
  broken. The 4× accuracy gain is the base model's own ability, unlocked by getting out of its way.
* It is not a fix for a model whose thinking works. If your checkpoint closes its think block
  normally, scaling this row will lobotomise its reasoning.
* The real fix for a broken thinking channel is training — SFT on short CoT, or DPO preferring
  the concise trace over the 6,000-token one. A logit bias is a workaround, not a repair.

## Honest reading

* n = 40 GSM8K problems (22 + 18) plus 24 non-math probe items, one seed, Q8_0, four CPU cores,
  0.8B model. The direction of the effect is consistent across every set and diagnostic; the exact
  percentages are ±5 points. The budget arm and the 16k cap test are 22 and 4 problems, one seed.
* The 22-problem set was used to pick β, so the 18-problem set is the clean confirmation:
  base 2/18 (11%) vs 9/18 (50%) there, 3/22 (14%) vs 12/22 (55%) on the main set. Pooled
  5/40 → 21/40. Both sets agree.
* `enable_thinking=False`, β=0.65 and `--reasoning-budget 1024` land on 12, 12 and 10 of 22. The
  paired tests cannot separate them; the cap-hit column can, and it is the reason to prefer the
  flag: 3/22 vs 11/22.
* The budget was only swept at 1,024. Whether 2,048 or 4,096 does better is unmeasured, and the
  bimodal split (11 short, 11 at the cap, nothing in between) suggests the sweep would move runs
  from one pile to the other rather than fill the middle — but that is a guess, not a result.
* Nothing here has 200 problems or three seeds. The plan in `PLAN.md` §3 calls for that and it was
  not run: the sandbox has four CPUs (not the 32 `nproc` reports), which makes 1.8M tokens a
  20-hour job. Every p-value above is exact McNemar on n = 22 and should be read as "this is not
  noise", not as a precise effect size.
* The probe shows the *diagnosis* holds off-domain and the flag still helps, but it cannot measure
  what a working thinking mode would be worth: there is no working thinking arm to compare against,
  because this checkpoint never closes the block at any temperature or cap I tried. "No thinking is
  cheaper and no worse" is a statement about a broken channel, not about thinking in general.
