"""Recover the exact edit Astra published (RikiyaT/Qwen3.5-0.8B-weight-space-programming)
from the checkpoint itself, instead of re-deriving it.

Their edit is rank-1 on 64 columns of down_proj in layers 15 and 19:

    W'[:, cols] = W[:, cols] - alpha * outer(u, u @ W[:, cols])

so the delta W' - W has rank 1 and its left singular vector is u. This script recovers u,
the 64 column ids, and alpha from the two checkpoints, and writes them next to the repo:

  edit/u_astra_layer{15,19}.npy   unit direction, 1024-d
  edit/cols_astra_layer{15,19}.npy the 64 column ids Astra actually used
  edit/astra_edit_info.json       alpha, per-layer relative weight change

It also checks the claim in this repo's README that Astra's columns are "the 64 columns with
the largest |u . W_col|" -- they are not (see astra_edit_info.json: overlap 31/64 and 18/64).

usage: python extract_astra.py --astra <dir> --base <dir> --out edit/
"""
import argparse, json, os, numpy as np, torch
from safetensors import safe_open

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
RESULTS = os.path.join(ROOT, "v4", "results")
MODELS = os.environ.get("MODELS", os.path.join(ROOT, "work"))

ap = argparse.ArgumentParser()
ap.add_argument("--astra", default=os.path.join(MODELS, "astra"))
ap.add_argument("--base", default=os.path.join(MODELS, "base"))
ap.add_argument("--out", default="edit")
ap.add_argument("--layers", default="15,19")
a = ap.parse_args()
L = [int(x) for x in a.layers.split(",")]
os.makedirs(a.out, exist_ok=True)

fa = safe_open(os.path.join(a.astra, "model.safetensors-00001-of-00001.safetensors"), "pt")
fb = safe_open(os.path.join(a.base, "model.safetensors-00001-of-00001.safetensors"), "pt")
info = {"layers": L}
for l in L:
    n = f"model.language_model.layers.{l}.mlp.down_proj.weight"
    W0 = fb.get_tensor(n).float().numpy(); W1 = fa.get_tensor(n).float().numpy()
    D = W1 - W0
    U, S, Vt = np.linalg.svd(D, full_matrices=False)
    u = U[:, 0]; v = Vt[0]
    cols = np.flatnonzero(np.abs(v) > 1e-7)
    alpha = -v[cols] * S[0] / (u @ W0[:, cols])
    top64 = np.sort(np.argsort(-np.abs(u @ W0))[:64])
    np.save(f"{a.out}/u_astra_layer{l}.npy", u.astype(np.float32))
    np.save(f"{a.out}/cols_astra_layer{l}.npy", cols.astype(np.int32))
    info[str(l)] = {"rank1_energy": float(S[0] ** 2 / (S ** 2).sum()),
                    "alpha_median": round(float(np.median(alpha)), 4),
                    "alpha_std": round(float(np.std(alpha)), 5),
                    "n_cols": int(len(cols)),
                    "relative_weight_change": round(float(np.linalg.norm(D) / np.linalg.norm(W0)), 5),
                    "overlap_with_top64_by_abs_uW": int(len(set(cols.tolist()) & set(top64.tolist())))}
    print(l, info[str(l)], flush=True)
json.dump(info, open(f"{a.out}/astra_edit_info.json", "w"), indent=1)
print("wrote", a.out)
