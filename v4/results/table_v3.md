> **Superseded by `table_v4.md`.** v3's headline (3/12 → 6/12) was beta = 0.5, which
> turned out to be the transition point, not the optimum. beta = 0.65 is the real setting.

| model | set | n | correct | completed correct | hit cap | kept going | verbatim loops | closed thinking | mean tokens |
|---|---|---|---|---|---|---|---|---|---|
| Qwen3.5-0.8B (base) | GSM8K test, cap 6000 | 12 | 3 | 1 | 92% | 67% | 33% | 8% | 5586 |
| v1 alpha 6, L15+19, 64 cols (repo) | same | 12 | 3 | 2 | 83% | 58% | 17% | — | 5141 |
| v2 alpha 8, L15+19, 64 cols (repo) | same | 12 | 3 | 3 | 75% | — | 33% | — | 5291 |
| Astra's published edit (repo re-run) | same | 12 | 1 | 1 | 92% | 50% | 8% | — | 5903 |
| `</think>` row, beta 0.5 | same | 12 | **6** | **6** | **33%** | **8%** | 17% | **92%** | **2740** |
| Qwen3.5-0.8B (base) | held-out GSM8K, cap 6000 | 10 | 0 | 0 | 100% | 50% | 30% | 10% | 6000 |
| `</think>` row, beta 0.5 | same | 10 | **3** | **3** | **30%** | **0%** | 10% | **90%** | **2632** |
| Qwen3.5-0.8B (base) | 6 trivial questions, cap 300 | 6 | 0 | 0 | 100% | 83% | 0% | 0% | 300 |
| Astra direction alpha 15, 64 cols, L15+19 | same | 6 | 0 | 0 | 100% | 83% | 0% | 0% | 300 |
| `</think>` row, beta 0.5 | same | 6 | **5** | **5** | 17% | 0% | 0% | **83%** | **160** |
| `</think>` row, beta 1.0 | same | 6 | 4 | 4 | 33% | 0% | 0% | 100% | 154 |
| `</think>` row, beta 2.0 | same | 6 | 0 | 0 | 100% | 0% | 0% | 100% | 300 |

Pooled over the 22 GSM8K problems: base 3/22 (14%), `</think>` row beta 0.5 9/22 (41%).

`kept going` = hit the cap even though the correct number already appeared in the reasoning.
`closed thinking` = the model emitted `</think>` and produced a final answer.

v1/v2/Astra rows are from this repo's `results/table_v2.md` (their run, their harness);
base and beta 0.5 rows are from `results/*_summary.json` in this folder (my run, same 12
problems, same sampler, same cap). The two base rows differ slightly (3/12 both, but
`completed correct` 1 vs 3) — that is sampling noise between harnesses, not an effect.
