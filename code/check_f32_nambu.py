"""float32 vs float64 on identical configurations for a finished number-projected Nambu VAFQMC-par run (--nambu --mf --nproj):
E_L (projected), phase, log|w_proj|, log|w_unproj| and the reweighted estimator sum Re(E s rw) / sum Re(s rw), rw = |w_proj|/|w_unproj|.
usage: VAFQMC_QR=2 python check_f32_nambu.py PKL Lx Ly N0 U tau L Nq [chains=64] [burn=100] [tp=0] [tpp=0]
Samples with the float32 sweep (as in production), evaluates both precisions on the same fields."""
import sys, os, pickle, time
import numpy as np, jax, jax.numpy as jnp
jax.config.update("jax_enable_x64", True)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from vafqmc import hopping
import vafqmc_nambu as vn

pkl, Lx, Ly, N0, U, tau, L, Nq = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), float(sys.argv[5]), float(sys.argv[6]), int(sys.argv[7]), int(sys.argv[8])
nch = int(sys.argv[9]) if len(sys.argv) > 9 else 64; burn = int(sys.argv[10]) if len(sys.argv) > 10 else 100
tp = float(sys.argv[11]) if len(sys.argv) > 11 else 0.0; tpp = float(sys.argv[12]) if len(sys.argv) > 12 else 0.0
N = Lx * Ly
th = jax.tree_util.tree_map(jnp.asarray, pickle.load(open(pkl, "rb")))
_, build = vn.nambu_builder(Lx, Ly, N0, U, L, tau, tp, tpp, False, 0.0)
p64 = build(th)
c32 = lambda t: jax.tree_util.tree_map(lambda x: x.astype(jnp.float32), t)
p32 = c32(p64)
h = hopping(Lx, Ly, tp, tpp); h32 = h.astype(np.float32)
sweep = jax.jit(vn.make_sweep())
key = jax.random.PRNGKey(7); key, k = jax.random.split(key)
xs = jnp.where(jax.random.bernoulli(k, 0.5, (nch, 2, L, N)), 1.0, -1.0).astype(jnp.float32)
t0 = time.time()
for _ in range(burn):
    key, k = jax.random.split(key); xs, acc = sweep(k, p32, xs)
print(f"{pkl}: {Lx}x{Ly} N0={N0} U={U} L={L} tau={tau} Nq={Nq} QR={os.environ.get('VAFQMC_QR', '0')}; {nch} chains, burn {burn} ({time.time()-t0:.0f}s, acc {float(acc):.2f})", flush=True)
out = {}
for name, p, hh, dt in (("f64", p64, h, jnp.float64), ("f32", p32, h32, jnp.float32)):
    _, _, _, logdens_n, _ = vn.make_funcs(jnp.asarray(hh), U, 0.0, None)
    ep = vn.make_proj(jnp.asarray(hh), U, N0, Nq)
    x = xs.astype(dt)
    cm = lambda f: jax.jit(lambda x: jax.tree_util.tree_map(lambda t: t.reshape(nch, *t.shape[2:]),
                       jax.lax.map(jax.vmap(f), x.reshape(nch // 4, 4, *x.shape[1:]))))   # chunks of 4 configurations (GPU memory)
    e, ph, lwp = cm(lambda xx: ep(p, xx))(x)
    lwu = cm(lambda xx: logdens_n(p, xx))(x)
    out[name] = dict(e=np.asarray(e, np.complex128), ph=np.asarray(ph, np.complex128), lwp=np.asarray(lwp, np.float64), lwu=np.asarray(lwu, np.float64))
    print(f"{name} done ({time.time()-t0:.0f}s)", flush=True)
a, b = out["f64"], out["f32"]
for k in ("e", "ph", "lwp", "lwu"):
    d = np.abs(a[k] - b[k]); print(f"|{k}_f64 - {k}_f32|: max {d.max():.3e}, median {np.median(d):.3e}  (typical |{k}| {np.median(np.abs(a[k])):.3g})")
print(f"phase flips (Re): {int(np.sum(np.real(a['ph']) * np.real(b['ph']) < 0))} of {nch}")
for nm, rr in (("f64", a), ("f32", b)):
    rw = np.exp(rr["lwp"] - rr["lwu"]); w = np.real(rr["ph"]) * rw
    E = np.sum(np.real(rr["e"] * rr["ph"]) * rw) / w.sum()
    print(f"{nm}: E over these samples {E:.6f} (E/N {E/N:.7f}), <s rw> {w.mean():.4f}")
