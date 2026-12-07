# qwen35-ramble-edit

> **v4 (2026): the direction edit does not fix the rambling — see [`v4/README.md`](v4/README.md).**
> 21/22 base runs never close their thinking block, 14/22 never emit a `\boxed{}`, and no
> direction in weight space changes that. What does is scaling the `</think>` row of the tied
> unembedding by 1.65: 3/22 → 12/22 correct on GSM8K, replicated on a fresh set (5/40 → 21/40
> pooled). The whole edit is 1024 numbers; `v4/scripts/patch_think_row.py` applies it in a second.

> **v5 (2026): the failure is not math-specific, and neither is the fix — see
> [`v4/README.md`](v4/README.md#does-it-generalise-a-non-math-probe).**
> On 24 non-math items (BIG-Bench-Hard + open-ended chat) the base model never closes its thinking
> block either — 0/18 boxed answers. `enable_thinking=False` answers 11/18. The ×1.65 row edit
> answers 6/18 and repeats `</think>` 211–491 times per item. The edit is a GSM8K-shaped demo;
> the flag is the fix.

> **v6 (2026): there is a third fix, and the switch finally has an explanation — see
> [`v4/README.md`](v4/README.md#the-third-fix-a-budget-that-forces-the-close).**
> `--reasoning-budget 1024` on the base model scores 10/22 against base's 1/22 (9 wins, 0 losses,
> exact McNemar p = 0.004) and is statistically indistinguishable from `enable_thinking=False`.
> It is also bimodal: 11 runs answer in ~1,300 tokens, 11 run to the cap — there is nothing in
> between. And a teacher-forced probe shows why the row edit is a switch: `</think>` is rank 6 at
> the first generated token (+16.4 logit) and rank 65,545 by token 50, so ×1.65 wins the first
> decision and none of the later ones. The 16,000-token cap test also landed: 4/4 of the hardest
> problems still never close, so the diagnosis is not a token-budget artifact.
>
> On a two-tool agent loop it behaves, as long as thinking is off: 4/4 prompts, 41–118 tokens,
> every turn ends in `tool_calls` or `stop`. With thinking on it solves 3/4 and the failure is the
> same pathology in miniature — an extra tool call, then an empty reply. See
> [Can you use it as an agent?](v4/README.md#can-you-use-it-as-an-agent).

> **Next (v4 scripts):** `v4/scripts/eval_budget.py` forces the thinking block closed after N tokens (budget forcing), and with budget -1 it gives a cap sweep. `v4/scripts/ci.py` reports completed-only accuracy with Wilson 95% intervals and `--paired` exact McNemar; `v4/scripts/table22.py` puts every arm on the same 22 items. The full GSM8K test set is in `v4/data/gsm8k_test.jsonl`. The v1 and v2 numbers below predate the strict scoring and are superseded by v4.

Removing the "keep talking" direction from **Qwen3.5-0.8B** by editing weights directly (no training), following the idea in Astra's video (https://youtu.be/1s59NzMI5m0) and their published edit (`RikiyaT/Qwen3.5-0.8B-weight-space-programming`).

The edit is rank-1 on 64 output columns of `mlp.down_proj` in layers 15 and 19 (131,072 weights, ~0.016% of the model):

```
u   = unit "rambling" direction in the residual stream (1024-d)
cols = the 64 columns of W_down whose output aligns most with u
W'[:, cols] = W[:, cols] - alpha * outer(u, u @ W[:, cols])
```

Astra's published edit has exactly this form with alpha = 6 (verified by rebuilding it hash-for-hash: `scripts/rebuild_astra.py`).

## How my direction was found (`scripts/find_direction.py`)

1. Generate base-model answers to 16 GSM8K **train** problems (thinking on, 2,500-token cap) -> `results/probe_base_gsm8k.jsonl`. All 16 hit the cap, so there were no cleanly-stopped answers to contrast with.
2. Instead, contrast tokens *within* those texts: "rambling" tokens = inside a repeated 8-gram, or more than 40 characters after the correct answer first appears; "productive" tokens = the rest.
3. Teacher-force the texts through the model, take the mean difference of the hidden state at layers 15 and 19 -> `u`.
4. Pick the 64 `down_proj` columns with the largest |u . W_col| and apply the update above (alpha 6, same as Astra).

Test problems (`results/gsm8k_sample.jsonl`, GSM8K test, seed 0) were never used to find the direction.

## Results

Same 12 GSM8K test problems, Qwen chat template with thinking on, temperature 0.6, top_p 0.95, top_k 20, presence_penalty 1.5, answer = last `\boxed{}`, **6,000-token cap**, llama.cpp Q8_0 on CPU.

| model | n | GSM8K acc | hit 6000 cap | verbatim loop rate | kept going after answer | mean tokens |
|---|---|---|---|---|---|---|
| Qwen3.5-0.8B (unedited) | 12 | 25% | 75% | 42% | 50% | 5738 |
| this repo's edit (v1) | 12 | 25% | 83% | 17% | 58% | 5141 |
| Astra's published edit | 12 | 8% | 92% | 8% | 50% | 5903 |

- **hit cap**: generation stopped at 6,000 tokens.
- **verbatim loop rate**: hit the cap and >=50% of the tail is repeated 8-grams.
- **kept going**: the correct number already appeared in the reasoning, but the model didn't stop.

### Honest reading

- n = 12 on CPU, so every row is +-1 problem of noise. Treat it as a smoke test, not a benchmark.
- My edit did **not** raise accuracy (3/12 both). It cut verbatim loops (42% -> 17%) and solved two problems in ~850 tokens that base needed ~5,700 for, but one problem base solved (idx 480) now hits the cap. Most remaining caps are "Wait, let's read the sentence again" re-checking, not loops.
- Astra's edit scores lowest here, but that is mostly the cap: in their own logs its correct answers have a median of ~9,200 tokens, so a 6,000 cap cuts it off. This is not a reproduction of their 13.8% -> 67.1% claim (different cap, sampler and problem set).
- Even on a trivial question ("3 apples + 4") the edited model still second-guesses itself ("Wait, is there a trick?") for 1,500 tokens. The edit trims some loops, it does not make the model concise.
- The 2,500-cap baseline (`results/base_cap2500_*`) was 0/8, all hitting the cap.

## v2: stronger edit (alpha 8)

Same direction `u`, same 64 columns, same layers 15 + 19, only alpha raised from 6 to 8 (`scripts/make_variant.py`). Same 12 test problems, same sampler, same 6,000 cap.

v1's 3/12 counted one problem (idx 1257) whose `\boxed{}` sat inside thinking that never finished. `scripts/compare_v2.py` counts **completed correct** only: right answer AND the model closed its thinking and answered (`finish == stop`).

| model | completed correct | hit cap | verbatim loops | mean tokens | mean tokens, completed correct | completed-correct idx |
|---|---|---|---|---|---|---|
| Qwen3.5-0.8B (unedited) | 3/12 | 9/12 | 5/12 | 5738 | 4952 | 480, 1020, 1101 |
| v1 (alpha 6) | 2/12 | 10/12 | 2/12 | 5141 | 844 | 1020, 1101 |
| Astra's published edit | 1/12 | 11/12 | 1/12 | 5903 | 4838 | 1257 |
| **v2 (alpha 8)** | **3/12** | 9/12 | 4/12 | 5291 | 3163 | 480, 799, 1101 |

Full table incl. the stopped runs: `results/table_v2.md`.

Other strengths tried on the same 12 (runs stopped once they could no longer reach 3):

- alpha 3: 1 completed correct in the first 8 (`results/a3_partial8_gsm8k.jsonl`), lost both 480 and 1020 to the cap.
- alpha 10: 1 completed correct in the first 8 (`results/a10_partial8_gsm8k.jsonl`), also lost 480 and 1020.
- layer 19 only, alpha 6: 2 completed correct in 12 (1101 in 4,515 tokens, 1020 in 1,125), 10/12 hit the cap. The machine reset before rows 1-10 were saved, so only the last two rows are in `results/l19a6_last2_gsm8k.jsonl`; the rest are from the run log.

### Honest reading of v2

- v2 ties base on completed answers (3/12) where v1 dropped to 2/12. It gets back 480 (which v1 lost), solves 799 (which base, v1 and Astra all missed, in 761 tokens), but loses 1020.
- Correct answers are shorter than base (mean 3,163 vs 4,952 tokens) and verbatim loops drop a little (4/12 vs 5/12). v1 loops less (2/12) and its two correct answers are much shorter, so v2 trades some of v1's brevity for not losing correct answers.
- alpha was picked on these same 12 problems, so this is selection on the test set, not held-out evidence. With n = 12 every row is +-1 problem of noise. A bigger, untouched set is needed before calling v2 better than base.
- Stronger is not simply shorter: alpha 3 and alpha 10 both did worse than alpha 8, and per-problem length moves a lot between runs.

## Run it on a laptop

See `scripts/run_on_laptop.md`.

- v1: one Q8_0 GGUF (~795 MB) on Release v0.1 (https://github.com/jazzpher/qwen35-ramble-edit/releases/tag/v0.1).
- v2: the same size, split in 3 parts on Release v0.2 (https://github.com/jazzpher/qwen35-ramble-edit/releases/tag/v0.2). Download all three into one folder and point llama.cpp at the first, it loads the rest by itself:

```
llama-server -m qwen35-0.8b-v2-alpha8-q8_0-00001-of-00003.gguf -c 8192 --jinja
```

Both run on CPU with 8 GB RAM (tested on a 2-CPU / 4 GB box).

## Reproduce

```
python scripts/eval_gsm8k.py <label> <max_tokens> <port> <n>   # against a llama-server
python scripts/analyze.py results/<label>_gsm8k.jsonl
python scripts/find_direction.py results/probe_base_gsm8k.jsonl --alpha 6 --k 64 --layers 15,19 --contrast both --out ./edited
python scripts/make_table.py
python scripts/make_variant.py <base_hf_dir> ./v2 --alpha 8 --layers 15,19 --k 64   # v2
python scripts/compare_v2.py base=results/base_gsm8k.jsonl v2=results/a8_gsm8k.jsonl
```
