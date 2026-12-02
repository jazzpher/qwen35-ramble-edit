# v4 results — Qwen3.5-0.8B, GSM8K, 6,000-token cap

Sampler identical to the repo's (`temperature 0.6, top_p 0.95, top_k 20, presence_penalty 1.5,
seed 0`), llama.cpp Q8_0, 4 CPU threads, `-np 4`.

## Main set — 22 problems (the 12 from v1/v2 + 10 never used before)

| config | correct | hit cap | mean tokens | thinking present |
|---|---|---|---|---|
| base | 3/22 (14%) | 95% | 5,774 | 22/22 |
| `</think>` ×1.4 | 7/22 (32%) | 59% | 4,366 | 22/22 |
| `</think>` ×1.5 | 9/22 (41%) | 32% | 2,690 | 13/22 |
| `</think>` ×1.65 | **12/22 (55%)** | 18% | 1,751 | 0/22 |
| `enable_thinking=False` | **12/22 (55%)** | 14% | 1,485 | 0/22 |
| `</think>` ×1.8 | 3/9 † | — | — | 0/22 |
| presence_penalty 0 | 0/8 † | 100% | 6,000 | 8/8 |
| Astra direction α=6 | 1/12 ‡ | 92% | 5,903 | 12/12 |
| Astra direction α=15 | 0/6 ‡ | 100% | 300 | 6/6 |

† stopped early — the trend was already clear and the remaining runs only cost CPU.
‡ measured on the 12-problem subset in v1/v2, not re-run on the 22.

## Confirmation set — 18 problems never used for any decision

| config | correct | hit cap | mean tokens |
|---|---|---|---|
| base | 2/18 (11%) | 89% | 5,737 |
| `</think>` ×1.65 | **9/18 (50%)** | 28% | 2,193 |

Pooled over all 40 problems: base **5/40 (12.5%)**, `</think>` ×1.65 **21/40 (52.5%)**.

## Perplexity (teacher-forced, productive vs ramble text)

| config | PPL productive | vs base | PPL ramble | ratio |
|---|---|---|---|---|
| base | 2.083 | — | 2.518 | 1.209 |
| `</think>` ×1.4 | 2.097 | +0.7% | 2.545 | 1.214 |
| `</think>` ×1.5 | 2.111 | +1.3% | 2.578 | 1.221 |
| `</think>` ×1.65 | 2.161 | +3.7% | 2.670 | 1.236 |

## The two things that matter

1. **Termination, not reasoning.** 21/22 base runs hit the cap; 14/22 never emit a `\boxed{}`;
   in 11/22 the gold number appears in the thinking and the run still ends with no answer.
2. **The fix is a mode switch.** β ≥ 0.6 ⇒ thinking empty in every run. β ≤ 0.4 ⇒ thinking present
   in every run. There is no setting in between that yields "reason, then stop".

## Files

| file | what |
|---|---|
| `base_gsm8k_cap6000.jsonl`, `base_heldout10.jsonl` | base on 12 + 10 |
| `b04_c6k_gsm8k.jsonl` | `</think>` ×1.4 on 22 |
| `b0.5_6000_gsm8k.jsonl`, `b0.5_hold10_gsm8k.jsonl` | `</think>` ×1.5 on 12 + 10 |
| `b065_c6k_gsm8k.jsonl` | `</think>` ×1.65 on 22 |
| `b065_fresh_gsm8k.jsonl` | `</think>` ×1.65 on the fresh 18 |
| `base_nothink_c6k_gsm8k.jsonl` | base, `enable_thinking=False`, 22 |
| `base_pp0_c6k_gsm8k.jsonl` | base, `presence_penalty 0` (8 runs, stopped) |
| `gsm8k_22.jsonl`, `gsm8k_fresh18.jsonl` | the problem sets |
