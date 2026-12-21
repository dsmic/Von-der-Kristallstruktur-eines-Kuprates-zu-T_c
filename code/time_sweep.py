"""GPU timing of the Nambu sweeps (12x12 cs_c2n state): old make_sweep vs make_sweep_proj (Nq, K). usage: python time_sweep.py PKL [chains=512] [cases]"""
import sys, os, time, pickle
import numpy as np, jax, jax.numpy as jnp
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import vafqmc_nambu as vn
pkl = sys.argv[1]; nch = int(sys.argv[2]) if len(sys.argv) > 2 else 512
cases = sys.argv[3] if len(sys.argv) > 3 else "old,1:12,16:12,16:16,16:8,16:24,16:0"
th = jax.tree_util.tree_map(jnp.asarray, pickle.load(open(pkl, "rb")))
_, build = vn.nambu_builder(12, 12, 116, 4.0, 4, 0.5, 0.0, 0.0, True, 0.0)
p = jax.tree_util.tree_map(lambda x: x.astype(jnp.float32), build(th))
xs0 = jnp.where(jax.random.bernoulli(jax.random.PRNGKey(0), 0.5, (nch, 2, 4, 144)), 1.0, -1.0).astype(jnp.float32)
for c in cases.split(","):
    f_ = c.split(":"); nc = int(f_[3]) if len(f_) > 3 else nch
    xs0 = jnp.where(jax.random.bernoulli(jax.random.PRNGKey(0), 0.5, (nc, 2, 4, 144)), 1.0, -1.0).astype(jnp.float32)
    sw = vn.make_sweep() if f_[0] == "old" else vn.make_sweep_proj(116, int(f_[0]), int(f_[2]) if len(f_) > 2 else 32, int(f_[1]))
    key = jax.random.PRNGKey(1); t0 = time.time(); xs, acc = sw(key, p, xs0); xs.block_until_ready(); tc = time.time() - t0
    n = 3 if f_[0] in ("old", "1") else 1
    t0 = time.time()
    for i in range(n):
        key, k = jax.random.split(key); xs, acc = sw(k, p, xs)
    xs.block_until_ready(); print(f"{c:12s} ({nc} chains): {(time.time() - t0) / n:7.2f} s/sweep (first call incl. compile {tc:.1f}s), acc {float(acc):.3f}", flush=True)
