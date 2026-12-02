# What is in here

The whole edit is **1024 numbers**: one row of the tied unembedding, scaled by 1.65.

| file | what |
|---|---|
| `think_row_original.npy` | row 248069 (`</think>`) of the base model, fp32 |
| `think_row_boosted_beta0.65.npy` | the same row after `* 1.65` |
| `u_astra_layer{15,19}.npy` | Astra's recovered rank-1 direction, unit norm |
| `cols_astra_layer{15,19}.npy` | the 64 `down_proj` columns their edit touches |
| `u_astra.npz` | the two vectors above, packed |
| `directions.npz` | the `disc` / `post` / `rep` / `disc2` / `rep2` contrast directions, all 24 layers |
| `astra_edit_info.json` | recovered alpha, per-layer relative change |

The checkpoint itself is 1.7 GB and is *not* in this repo. It is one row of one tensor:

```bash
python scripts/patch_think_row.py Qwen/Qwen3.5-0.8B out --beta 0.65
```

or, if you want to apply it by hand, replace `model.language_model.embed_tokens.weight[248069]`
with `think_row_boosted_beta0.65.npy`. Every other one of the 772M weights is unchanged.
