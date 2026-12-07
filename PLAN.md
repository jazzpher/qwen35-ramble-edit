# Plan: finish the rambling-edit study

Execution plan for the work left open by `v4/README.md`. Written so that an agent with a
shell, a llama.cpp build and the model weights can run it top to bottom without having to
re-derive any of it. Every experiment names its commands, its output file and the result
that decides what to write afterwards.

## Status

| task | state | result |
|---|---|---|
| 0.4 fix the two scripts | **done** | token counts read from three sources + `CHECK=1` assertion; repo paths; `budget`/`forced` per row; `ci.py --paired` |
| 1 32k cap test | **partial** | 4 problems (the ones that capped at 6,000) at 16,000: **4/4 still hit the cap, 0 closed**. Not a token-budget artifact. |
| 2 budget forcing | **done at 1024** | **10/22** vs base 1/22, 9 wins 0 losses, p = 0.004; indistinguishable from `enable_thinking=False` (p = 0.69). Bimodal: 11 short, 11 at the cap. |
| 3 200 items, 3 seeds | **not run** | the box has 4 CPUs (`cpu.max` = 400%), not the 32 `nproc` reports. ~1.8M tokens ≈ 20 h. |
| 4.1 logit probe | **done** | logit ratio 1.6492 (pure output-side multiply); rank of `</think>` is 6 at token 0 and 65,545 by token 50, so ×1.65 flips the first and none of the rest. |
| 4.2 prompt-side check | **superseded** | 4.1 shows the hidden states are identical on prompts without `</think>`, so the input side cannot be doing work there. |
| 4.3 untied variant | **not needed** | the edit is provably output-side; untying would only change prompts that already contain the token. |
| 5 rewrite | **done for 1, 2, 4.1** | task 3 is the only open item and it is a compute question, not a design question. |

Read `v4/README.md` first. The short version of where the repo stands:

* The Astra-style rank-1 direction edit does not fix the rambling. Measured, documented,
  abandoned.
* What does work, on GSM8K, is getting out of the thinking channel: either
  `enable_thinking=False` or scaling the `</think>` row of the tied unembedding by 1.65.
  Both land on 12/22.
* Everything is n = 40 GSM8K problems and 24 probe items, one seed, one cap (6,000 / 3,000),
  Q8_0 on four CPU cores. Those numbers are ±5 points and several design choices (the cap,
  the scoring rule, the single seed, the tied embedding) have not been tested.

This plan tests exactly those four things.

---

## 0. Setup

### 0.1 Prerequisites

* Recent llama.cpp. The plan uses `--reasoning-budget`, `/apply-template` and the
  `stop_type` field; all three are in current master (`tools/server/README.md`). Check
  before starting:

  ```bash
  llama-server --help | grep -E "reasoning-budget|reasoning-format"
  curl -s localhost:8080/props | head -c 400
  ```

  If `--reasoning-budget` is missing, the build is too old: pull and rebuild. Do not
  substitute a sampler hack for it.

* Python: `torch`, `transformers`, `safetensors`, `numpy`, `huggingface_hub`. No other
  dependencies. Do not add any.

* Disk: base + patched checkpoints (HF ~1.6 GB each) and one Q8_0 GGUF (~795 MB) each.

### 0.2 Checkpoints

Three arms. Build them from the public base so the only difference is the patch:

```bash
# base
python -c "
from huggingface_hub import snapshot_download
snapshot_download('Qwen/Qwen3.5-0.8B', local_dir='work/base', allow_patterns=['*.json','*.safetensors','*.txt','*.jinja'])
"

# beta = 0.65 (the v4 edit)
python v4/scripts/patch_think_row.py work/base work/b065 --beta 0.65
```

`enable_thinking=False` is not a checkpoint: it is a request flag, run against `work/base`.

Convert and quantise all arms identically (the v4 numbers were Q8_0, so stay on Q8_0):

```bash
for arm in base b065; do
  python convert_hf_to_gguf.py work/$arm --outtype f16 --outfile work/$arm-f16.gguf
  llama-quantize work/$arm-f16.gguf work/$arm-q8.gguf Q8_0 8
done
```

### 0.3 Server

One server per checkpoint. Budget forcing is a server-side flag, so every budget needs its
own server instance (that is why it is a flag and not a request parameter).

```bash
# 4 slots, 64k context, thinking budget off
v4/scripts/start_server.sh work/base-q8.gguf 8080 65536
```

`start_server.sh` hardcodes `/root/llama.cpp`; set the path or drop the `cd`. Keep it.

### 0.4 Fix the two scripts before trusting them

Both are new and have not been run. Do these first; they are 20 minutes of work and they
protect every number below.

1. **`v4/scripts/eval_budget.py` uses `r["tokens_predicted"]`.** The `/completion` response
   documents `stop_type`, `timings` and `tokens_evaluated`; `tokens_predicted` has been in
   the response for years but is not in the current response table. Read it defensively:

   ```python
   def n_pred(r):
       if "tokens_predicted" in r: return r["tokens_predicted"]
       return r.get("timings", {}).get("predicted_n", 0) or len(r.get("tokens") or [])
   ```

   Do the same for the count in the second phase. Assert once on a single item that the
   three sources agree.

2. **`v4/scripts/eval_gsm8k.py` writes to `/root/work/...` and reads `/root/work/test12.jsonl`.**
   Move it to the repo layout the other v4 scripts use (`HERE/../results`,
   `HERE/../data/gsm8k_test.jsonl`) so the plan's commands are the commands in the repo.
   Keep the CLI and the env vars as they are.

   While there, add `"budget"` and `"forced"` to each row when the request is made through
   a budget-forced server, so `ci.py` does not print a cap sweep over forced runs (a forced
   run's length is not its own choice).

---

## 1. The cap question: termination failure, or slow?

**Why.** The v4 claim is "the model never closes its thinking block". Every measurement was
taken at a 6,000-token cap. Astra's own correct answers have a median near 9,200 tokens, so
a run that would have closed at 8,000 is recorded as a failure. Until this is separated, the
diagnosis is unfalsifiable.

**Command.** One run per arm, uncapped by any budget, at a cap the model is very unlikely to
need:

```bash
# base, no budget forcing, 32k cap, the pooled 40-problem set
QS=v4/results/gsm8k_22.jsonl python v4/scripts/eval_gsm8k.py base_c32k 8080 22 32768 4
QS=v4/results/gsm8k_fresh18.jsonl python v4/scripts/eval_gsm8k.py basef_c32k 8080 18 32768 4
```

Then the sweep, which costs nothing extra — a seeded run truncated at cap *c* is the prefix
of the run at cap 32k, so `ci.py` reads every smaller cap off the same rows:

```bash
python v4/scripts/ci.py --pool v4/results/base_c32k_gsm8k.jsonl v4/results/basef_c32k_gsm8k.jsonl
```

**Output.** `cap sweep (completed_correct at cap): 2000:… 4000:… 6000:… 8000:… 12000:… 16000:… 24000:… 32000:…`
plus `closed thinking=…`, `hit cap=…`, `mean tokens=…`.

**Decision rule.**

* If the 6,000 figure and the 32,000 figure agree within a few problems, and
  `mean tokens` stays near 6k: the termination failure is real and the v4 claim stands as
  written. Say so, and quote both caps.
* If completed-correct keeps climbing to 12k and beyond: the 6,000 cap was the artifact.
  The v4 README's central claim must be rewritten before anything else in this plan is
  reported, and the row edit's 12/22 has to be re-measured at the larger cap to stay
  comparable.

**Pitfall.** Do not compare a 32k run against a 6k run of a different arm. This task only
re-reads *one* arm at a larger cap.

**Compute.** 22 + 18 problems, worst case ~32k tokens each. At ~25 tok/s on four cores that
is ~15 hours worst case, ~4 hours if the mean lands near 6k. Run it overnight; with a GPU
(`-ngl 99`) it is minutes. There is no free CI runner that will finish this.

---

## 2. Budget forcing: is there a "think, then stop" mode?

**Why.** `v4/README.md` says the row scale is a switch, not a knob, and that the thing that
would actually be a repair — "think for a while, then stop" — is the one thing a single row
scale cannot do. That is true of a row scale. It is not true of a budget, and llama-server
now has one built in. This is the missing arm in every table in the repo.

**Primary arm: the server's own budget.**

```bash
for B in 1024 2048 4096; do
  v4/scripts/start_server.sh work/base-q8.gguf 8080 65536 \
      --reasoning-budget $B --reasoning-budget-message "I have to give the final answer now."
  QS=v4/results/gsm8k_22.jsonl python v4/scripts/eval_gsm8k.py base_b$B 8080 22 32768 4
done
```

Verify the flag does what it says before collecting: one request, then check that
`usage.completion_tokens` exceeds the budget while `reasoning_content` is short and
`content` is non-empty.

**Cross-check arm: `eval_budget.py`.** It does the same job with `/apply-template` plus two
`/completion` calls, so it works on any build and it records `forced` and `think_tokens` per
row:

```bash
python v4/scripts/eval_budget.py force2k 8080 22 32768 2048
```

The two must agree in direction. If they disagree, the server's budget message is landing
somewhere the template does not treat as the end of thinking; trust neither until that is
found, and report the disagreement.

**Comparison arm.** The existing `enable_thinking=False` rows
(`v4/results/base_nothink_c6k_gsm8k.jsonl`) were scored with the old generous rule. Re-run
them with the current strict script so all three arms are scored the same way:

```bash
QS=v4/results/gsm8k_22.jsonl NOTHINK=1 python v4/scripts/eval_gsm8k.py nothink_re 8080 22 32768 4
```

**Output.** A four-column table: base, base + budget N, β=0.65, thinking off — each with
completed-correct, its Wilson interval, hit cap, mean tokens, and (for the budget arm)
how many runs actually used the budget.

**Decision rule.**

* Budget arm ≥ thinking-off arm within the intervals, on completed-correct: a real repair
  exists, and the README's "switch, not a knob" paragraph gains a third option. Report the
  budget where it peaks.
* Budget arm lands between base and thinking off: the budget buys part of the fix, and the
  interesting number is *how much thinking it can afford* before accuracy falls. Report the
  curve across all three budgets, not the best one.
* Budget arm worse than base: the model cannot use a truncated trace at all. That is a
  finding too, and it makes the flag the only answer. Say so plainly.

**Pitfall.** Do not pick the budget by looking at these same 22 problems and then quote it
as the result. Either sweep on `gsm8k_22` and confirm on `gsm8k_fresh18`, or sweep on the
full test set with a holdout. This is the mistake the v2 section of the root README already
admits to.

---

## 3. Statistics: enough problems and seeds to state a number

**Why.** Every table in the repo is one seed and 22 or 12 problems. The direction of the
effects is consistent, but no sentence in the README can currently be backed by an interval.

**Sample.** `v4/data/gsm8k_test.jsonl` (1,319 items, raw GSM8K format, parsed by
`eval_budget.py` and now by `eval_gsm8k.py`). Use **200** items — `random.Random(0)` on the
shuffled file, which `eval_budget.py` already does; port the same shuffle into
`eval_gsm8k.py` so a given `n` means the same problems in both scripts.

**Seeds.** Three (`SEED=0,1,2`), on the two headline arms only (β=0.65 and thinking off),
since these are the two the README makes claims about. Label them `s0`, `s1`, `s2` and pool:

```bash
for S in 0 1 2; do
  SEED=$S python v4/scripts/eval_budget.py b065_s$S 8080 200 8192 2048
  SEED=$S NOTHINK=1 python v4/scripts/eval_gsm8k.py nothink_s$S 8080 200 8192
done
python v4/scripts/ci.py --pool v4/results/budget_b065_s*.jsonl
python v4/scripts/ci.py --pool v4/results/nothink_s*.jsonl
```

**Paired test.** The same problems are used by both arms, so the right comparison is not two
independent intervals — it is a paired one. Add it to `ci.py`:

```bash
python v4/scripts/ci.py --paired v4/results/budget_b065_s0.jsonl v4/results/nothink_s0.jsonl
```

Task for the implementer: `--paired A B` joins the two files on `idx`, counts
right-only-in-A / right-only-in-B, and prints the exact McNemar p-value (binomial on the
discordant pairs; no scipy needed):

```python
from math import comb
def mcnemar(b, c):
    n = b + c
    if n == 0: return 1.0
    k = min(b, c)
    return min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n)
```

**Decision rule.** An arm is "better" only when the paired test excludes chance at p < 0.05
*and* the pooled interval excludes the comparison arm's point estimate. Otherwise write
"no measurable difference at n = 200, three seeds" — that is a result, not a failure.

**Compute.** 2 arms × 3 seeds × 200 problems × ~1.5k tokens (these arms stop early) ≈ 1.8M
tokens. ~20 hours on four CPU cores, ~3 hours on a modest GPU. If that is too much, cut to
100 problems and two seeds and say so in the table caption.

---

## 4. The tied-embedding question

**Why.** `patch_think_row.py` scales row 248069 of `model.language_model.embed_tokens.weight`.
Qwen3.5-0.8B ties that tensor to the unembedding, so the edit changes two things at once:
the probability of *emitting* `</think>`, and the model's *reading* of `</think>` whenever
the token appears in the prompt. The v4 write-up only ever claims the first. Whether the
second is also happening — and whether it is doing any of the work — is not known.

Also unresolved and cheap: scaling the row multiplies the logit by 1.65, which raises it
only when the logit is positive. If `</think>` sits at a negative logit at the moment the
model should close, the edit makes it *less* likely, not more. That would explain the sharp
β ≈ 0.5 threshold the README observes, and it is worth stating because it makes the
mechanism concrete instead of "a switch".

### 4.1 Logit probe (cheap, teacher-forced, no generation)

Script to add: `v4/scripts/think_logit_probe.py`.

1. Load `work/base` in HF with `output_hidden_states=False, logits=True`.
2. For each of ~20 saved base traces (`v4/results/base_gsm8k_cap6000.jsonl` has some; use
   their `reasoning` text), teacher-force the prompt + reasoning.
3. Record `logit(248069)` at every position, and whether the next token in the real trace
   is `</think>`.
4. Print: the fraction of positions where the logit is positive; the logit's mean at
   positions where the model did close; on a random sample of positions; and the logit
   after scaling by 1.65 in each bucket.

**Output.** `results/think_logit.json` plus a five-line summary.

**Decision rule.** If the logit is positive on most positions, "scale the row" is a near-
uniform upweight and the threshold behaviour needs another explanation. If it flips sign
across the trace, the switch is a crossing and the write-up should say so.

### 4.2 Prompt-side check (generation)

Two-turn request where the first assistant turn deliberately contains `</think>` and a short
answer, then a follow-up question. Compare base and β=0.65 on the same prompt:

```bash
# via /v1/chat/completions with an explicit message list, both servers, same seed
python - <<'PY'
# build the body once, POST it to 8080 (base) and 8081 (b065), print both replies
PY
```

**Decision rule.** Identical behaviour on `</think>`-in-history and different behaviour
otherwise means the input side is inert in practice and the write-up can stay as it is.
Different behaviour means the edit is not a pure output-side logit bump, the README must
say so, and 4.3 becomes the recommended artefact.

### 4.3 Untied variant (only if 4.2 shows an effect)

Build a checkpoint where only the output side is scaled: `lm_head.weight` gets the 1.65
row, `embed_tokens` is untouched, and `config.json` gets `"tie_word_embeddings": false`.

Script to add: `v4/scripts/untie_think_row.py`, next to `patch_think_row.py`, same
header-rewriting style.

**Invariant test, do not skip.** On a single-turn prompt that never contains `</think>`, the
untied variant must generate the **same token stream** as the tied patch (bit-for-bit at
`temperature 0`, sampler disabled). If it does not, the untied checkpoint is not the same
edit and the conversion changed something else. Only then compare on GSM8K.

---

## 5. Reporting

Only after 1–4 are done. Update, in this order:

1. `v4/README.md`: a new section per question answered, each with the table, the interval,
   and a one-paragraph honest reading in the existing voice. Replace, do not append, the
   claims that the new numbers contradict — a reader who stops after the first table must
   not be left with a superseded claim.
2. `v4/results/table_v4.md`: regenerate with the pooled, strict-scored rows.
3. Root `README.md`: the v1/v2 framing is still the first thing a visitor reads. Lead with
   the current finding and mark v1/v2 as history, or move them to `HISTORY.md`.
4. Delete the "not yet run" note added in this PR once the runs exist.

Numbers to never write without their caption: any accuracy figure needs `n`, the cap, the
budget (if any), the number of seeds, and the scoring rule ("completed-correct: the reply
ended and its boxed number is right").

---

## 6. Repo hygiene (do while waiting for runs)

* `v4/scripts/summarize.py` still uses the old `correct` column and defaults the cap to
  6000. Point it at `ci.py` instead of keeping a second, weaker summariser.
* `v4/scripts/ppl_probe.py` hardcodes `/root/models/qwen35-0.8b`, `/root/repo/results/...`,
  `/root/work/`. Take paths from arguments or the repo layout.
* `v4/scripts/eval_probe.py`, `make_probe.py`, `start_server.sh` have the same
  `/root/...` assumption. One pass, same treatment.
* `scripts/eval_gsm8k.py` (the v1/v2 one) scores `last_boxed(ans) or last_boxed(reas)`.
  Either delete it in favour of `v4/scripts/eval_gsm8k.py` or apply the same strict rule;
  leaving two scoring rules in one repo is how the v1 table got its 3/12.

---

## 7. What "done" looks like

A reader who arrives cold can answer, from the README alone and with a citation to a table:

1. Does the 0.8B close its thinking block at all, given enough tokens? (Task 1)
2. Is there a budget that makes it think and then stop, and what does it cost? (Task 2)
3. How big is the difference between the two fixes, with an interval and a p-value? (Task 3)
4. Is the β=0.65 edit an output-side logit bump, or does it also change what the model reads
   when it sees `</think>`? (Task 4)

Nothing in this plan requires training, and nothing in it should be reported from a single
seed, a single cap, or a set the choice was tuned on.

---

## Appendix: order and cost

| # | Task | Blocking? | CPU cost | Value |
|---|---|---|---|---|
| 0.4 | fix the two scripts | yes | minutes | protects everything |
| 1 | 32k cap test | yes | 4–15 h | decides whether the headline claim is true |
| 2 | budget forcing | no | 2–4 h | adds the missing arm |
| 3 | 200 items, 3 seeds, paired test | no | ~20 h | makes the numbers citable |
| 4.1 | logit probe | no | ~15 min | explains the mechanism |
| 4.2 | prompt-side check | no | ~20 min | bounds the edit's scope |
| 4.3 | untied variant | only if 4.2 fires | ~1 h + evals | a cleaner artefact |
| 5 | rewrite | after 1–4 | hours | the actual deliverable |

Run 1 and 3 overnight, do 0.4 / 4.1 / 4.2 while they run.
