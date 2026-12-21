"""Locality test (stage a): cut the displacement-indexed SBP weights beyond torus distance R.
Sets attn[..., i] = 0 (every layer) and W[:, i, :] = 0 for all displacement classes i with |i| > R; f0, lam and all
size-independent weights stay. Evaluate the result with nqs_sbp.py ... --init out.mpack --iters 0.
With --mean the cut weights are replaced by their mean over the cut classes (uniform background = mean pooling)
instead of zero.
Usage: python trunc_mpack.py in.mpack Lx Ly R out.mpack [--keep-attn | --keep-W] [--mean]"""
import sys, numpy as np, flax.serialization as fs

src, Lx, Ly, R, dst = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), float(sys.argv[4]), sys.argv[5]
keep_attn, keep_W, mean = "--keep-attn" in sys.argv, "--keep-W" in sys.argv, "--mean" in sys.argv
idx = np.arange(Lx * Ly)
dx = np.minimum(idx % Lx, Lx - idx % Lx); dy = np.minimum(idx // Lx, Ly - idx // Lx)
far = np.hypot(dx, dy) > R + 1e-9                     # displacement class i = dx + Lx*dy, as DID in nqs_sbp.py
d = fs.msgpack_restore(open(src, "rb").read())
p = d["params"]
n = 0
for k, v in p.items():
    if isinstance(v, dict) and "attn" in v and not keep_attn:
        a = np.array(v["attn"]); a[..., far] = a[..., far].mean(-1, keepdims=True) if mean else 0; v["attn"] = a; n += 1
if "W" in p and not keep_W:
    w = np.array(p["W"]); w[:, far, :] = w[:, far, :].mean(1, keepdims=True) if mean else 0; p["W"] = w; n += 1
open(dst, "wb").write(fs.msgpack_serialize(d))
print(f"R={R}: {far.sum()}/{Lx * Ly} displacement classes cut in {n} arrays -> {dst}")
