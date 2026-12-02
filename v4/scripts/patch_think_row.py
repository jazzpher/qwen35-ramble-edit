"""The winning edit, as a standalone 1-second patch.

Qwen3.5-0.8B does not close its thinking block: after it has already written the correct
answer it keeps re-checking until the token cap. The cause is not a missing capability, it is
that the logit of </think> never wins against the "keep going" continuation. So scale the
</think> row of the (tied) unembedding by 1 + beta.

That is 1024 bf16 weights out of 772M (0.00013% of the model). beta = 0.65.

usage: python patch_think_row.py <base_dir> <out_dir> [--beta 0.65]
"""
import argparse, json, os, shutil, struct, numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("base"); ap.add_argument("out"); ap.add_argument("--beta", type=float, default=0.65)
ap.add_argument("--token", type=int, default=248069, help="</think>")
ap.add_argument("--tensor", default="model.language_model.embed_tokens.weight")
a = ap.parse_args()

os.makedirs(a.out, exist_ok=True)
st = [f for f in os.listdir(a.base) if f.endswith(".safetensors")][0]
src, dst = os.path.join(a.base, st), os.path.join(a.out, st)
for fn in os.listdir(a.base):
    if fn != st and not fn.startswith("."):
        d = os.path.join(a.out, fn)
        if not os.path.exists(d): os.symlink(os.path.abspath(os.path.join(a.base, fn)), d)
if os.path.exists(dst): os.remove(dst)
shutil.copyfile(src, dst)

with open(dst, "r+b") as f:
    n = struct.unpack("<Q", f.read(8))[0]
    hdr = json.loads(f.read(n)); start = 8 + n
    mm = hdr[a.tensor]
    assert mm["dtype"] == "BF16", mm["dtype"]
    H = mm["shape"][1]
    off = start + mm["data_offsets"][0] + a.token * H * 2
    f.seek(off)
    bits = np.frombuffer(f.read(H * 2), np.uint16).copy()
    row = (bits.astype(np.uint32) << 16).view(np.float32)
    new = (row * (1.0 + a.beta)).astype(np.float32)
    uu = new.view(np.uint32).astype(np.uint64)
    nb = ((uu + 0x7FFF + ((uu >> 16) & 1)) >> 16).astype(np.uint16)   # round-to-nearest-even
    f.seek(off); f.write(nb.tobytes())
    print(f"row {a.token}: |row| {np.linalg.norm(row):.4f} -> {np.linalg.norm(new):.4f}  (beta {a.beta})")
print("wrote", a.out)
