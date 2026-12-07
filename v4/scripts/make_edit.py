"""Apply a rank-1 direction edit to Qwen3.5-0.8B weights, in place on a copy of the safetensors.

modes
  ablate   W' = W - alpha * u (u^T W)     remove the component along u from every output row
  amplify  W' = W + alpha * u (u^T W)     push states further along u

targets: down_proj (mlp write) and/or o_proj (attention write) -- both write into the
residual stream, which is where u lives.

Sparse variant (k>0) keeps the repo's trick of touching only the k columns with the
largest |u.W|; k=0 means a true rank-1 projection over all columns.

usage: python make_edit.py <u.npz> <prefix> <out_dir> --alpha 1.0 --layers 8-22 --mode ablate --k 0 --target down
"""
import argparse, json, os, shutil, struct, numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
RESULTS = os.path.join(ROOT, "v4", "results")
MODELS = os.environ.get("MODELS", os.path.join(ROOT, "work"))

ap = argparse.ArgumentParser()
ap.add_argument("npz"); ap.add_argument("prefix"); ap.add_argument("out")
ap.add_argument("--alpha", type=float, default=1.0)
ap.add_argument("--layers", default="0-23")
ap.add_argument("--mode", default="ablate", choices=["ablate", "amplify"])
ap.add_argument("--k", type=int, default=0)
ap.add_argument("--target", default="down")
ap.add_argument("--base", default=os.path.join(MODELS, "base"))
ap.add_argument("--extra", action="append", default=[], help="npz:prefix[:alpha] applied after the first edit")
ap.add_argument("--boost_token", type=int, default=0)
ap.add_argument("--beta", type=float, default=0.0)
ap.add_argument("--cols_pattern", default=None, help="npy per layer with explicit column ids, {l} substituted")
a = ap.parse_args()

def rng(s):
    if "-" in s and "," not in s:
        lo, hi = s.split("-"); return list(range(int(lo), int(hi) + 1))
    return [int(x) for x in s.split(",")]

LAYERS = rng(a.layers)
U = np.load(a.npz)
os.makedirs(a.out, exist_ok=True)
st = [f for f in os.listdir(a.base) if f.endswith(".safetensors")][0]
src = os.path.join(a.base, st); dst = os.path.join(a.out, st)
for fn in os.listdir(a.base):
    if fn != st and not fn.startswith("."):
        d = os.path.join(a.out, fn)
        if not os.path.exists(d): os.symlink(os.path.join(a.base, fn), d)
shutil.copyfile(src, dst)

meta = {"alpha": a.alpha, "layers": LAYERS, "mode": a.mode, "k": a.k, "target": a.target, "u": a.npz}
suffix = {"down": "mlp.down_proj.weight", "o": "self_attn.o_proj.weight"}[a.target]
with open(dst, "r+b") as f:
    n = struct.unpack("<Q", f.read(8))[0]; hdr = json.loads(f.read(n)); start = 8 + n
    for l in LAYERS:
        name = f"model.language_model.layers.{l}.{suffix}"
        mm = hdr[name]; assert mm["dtype"] == "BF16", mm["dtype"]
        s, e = mm["data_offsets"]
        f.seek(start + s)
        bits = np.frombuffer(f.read(e - s), np.uint16).reshape(mm["shape"])
        W = (bits.astype(np.uint32) << 16).view(np.float32).copy()      # (out, in)
        u = U[f"{a.prefix}_{l}"].astype(np.float32)
        u /= np.linalg.norm(u) + 1e-12
        uw = u @ W                                                       # (in,)
        if a.cols_pattern:
            idx = np.load(a.cols_pattern.format(l=l)).astype(int)
            m = np.zeros_like(uw); m[idx] = 1.0
            uw = uw * m
        elif a.k:
            idx = np.argsort(-np.abs(uw))[:a.k]
            m = np.zeros_like(uw); m[idx] = 1.0
            uw = uw * m
        sign = -1.0 if a.mode == "ablate" else 1.0
        Wn = W + sign * a.alpha * np.outer(u, uw)
        for spec in a.extra:
            parts = spec.split(":")
            npz2, pre2 = parts[0], parts[1]
            al2 = float(parts[2]) if len(parts) > 2 else a.alpha
            U2 = np.load(npz2)
            if f"{pre2}_{l}" not in U2: continue
            u2 = U2[f"{pre2}_{l}"].astype(np.float32); u2 /= np.linalg.norm(u2) + 1e-12
            uw2 = u2 @ Wn
            Wn = Wn + sign * al2 * np.outer(u2, uw2)
            meta[str(l)].setdefault("extra", []).append({"npz": npz2, "prefix": pre2, "alpha": al2})
        uu = Wn.view(np.uint32).astype(np.uint64)
        nb = ((uu + 0x7FFF + ((uu >> 16) & 1)) >> 16).astype(np.uint16)   # RNE -> bf16
        f.seek(start + s); f.write(nb.tobytes())
        rel = float(np.linalg.norm(Wn - W) / np.linalg.norm(W))
        meta[str(l)] = {"relative_change": rel, "nnz_cols": int((uw != 0).sum())}
        print("layer", l, "rel", round(rel, 5), "cols", int((uw != 0).sum()), flush=True)
if a.boost_token:
    # scale one row of the (tied) unembedding: raises that token's logit everywhere
    with open(dst, "r+b") as f:
        n = struct.unpack("<Q", f.read(8))[0]; hdr = json.loads(f.read(n)); start = 8 + n
        name = "model.language_model.embed_tokens.weight"
        mm = hdr[name]; s0, e0 = mm["data_offsets"]
        H = mm["shape"][1]
        off = start + s0 + a.boost_token * H * 2
        f.seek(off)
        bits = np.frombuffer(f.read(H * 2), np.uint16).copy()
        row = (bits.astype(np.uint32) << 16).view(np.float32)
        new = (row * (1.0 + a.beta)).astype(np.float32)
        uu = new.view(np.uint32).astype(np.uint64)
        nb = ((uu + 0x7FFF + ((uu >> 16) & 1)) >> 16).astype(np.uint16)
        f.seek(off); f.write(nb.tobytes())
        meta["boost"] = {"token": a.boost_token, "beta": a.beta,
                         "row_norm_before": float(np.linalg.norm(row)),
                         "row_norm_after": float(np.linalg.norm(new))}
        print("boosted", a.boost_token, "beta", a.beta, meta["boost"], flush=True)
json.dump(meta, open(os.path.join(a.out, "edit_info.json"), "w"))
print("saved", a.out)
