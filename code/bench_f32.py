"""float32 vs float64 for VAFQMC-Ising (GPU): per-sample accuracy of E_L, sign, log|O| on identical configurations,
timing of sweep and loss+grad, and the sampled energy. usage: python bench_f32.py L TAU CHAINS [Lx Ly Nup Ndn]"""
import os, sys, time
import numpy as np, jax, jax.numpy as jnp
jax.config.update("jax_enable_x64", True)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from vafqmc import hopping, init_params, make_funcs, make_loss, stats
from vafqmc_ising import make_sweep
L, tau, nch = int(sys.argv[1]), float(sys.argv[2]), int(sys.argv[3])
Lx, Ly, nu, ndn = (map(int, sys.argv[4:8]) if len(sys.argv) > 4 else (4, 8, 14, 14))
U = 8.0; N = Lx * Ly
h = hopping(Lx, Ly)
p64 = init_params(h, nu, ndn, U, L, tau, af=0.5, Lx=Lx); p64["a"] = jnp.full((L, N), np.arccosh(np.exp(tau / L * U / 2)))
c32 = lambda t: jax.tree_util.tree_map(lambda x: x.astype(jnp.float32), t)
res = {}
for name, p, hh, dt in (("f64", p64, h, jnp.float64), ("f32", c32(p64), h.astype(np.float32), jnp.float32)):
    el, ld, _ = make_funcs(jnp.asarray(hh, dt), U)
    sweep = make_sweep(); loss = make_loss(el, min(512, nch))
    vg = jax.jit(jax.value_and_grad(loss, has_aux=True))
    lw = jax.jit(jax.vmap(lambda pp, x: ld(pp, x) + 0.5 * jnp.sum(x ** 2), in_axes=(None, 0)))
    ev = jax.jit(jax.vmap(el, in_axes=(None, 0)))
    xs = jnp.where(jax.random.bernoulli(jax.random.PRNGKey(0), 0.5, (nch, 2, L, N)), 1.0, -1.0).astype(dt)
    key = jax.random.PRNGKey(1)
    for i in range(100): key, k = jax.random.split(key); xs, acc = sweep(k, p, xs)
    jax.block_until_ready(xs); t = time.time()
    for i in range(5): key, k = jax.random.split(key); xs, acc = sweep(k, p, xs)
    jax.block_until_ready(xs); ts = (time.time() - t) / 5
    (E, _), g = vg(p, xs, lw(p, xs)); jax.block_until_ready(g); t = time.time()
    for i in range(3): (E, aux), g = vg(p, xs, lw(p, xs))
    jax.block_until_ready(g); tg = (time.time() - t) / 3
    els, sgs = [], []
    for i in range(16):
        key, k = jax.random.split(key); xs, acc = sweep(k, p, xs)
        e_, s_, _ = ev(p, xs); els.append(np.asarray(e_, np.float64)); sgs.append(np.asarray(s_, np.float64))
    Em, err, s = stats(np.concatenate(els), np.concatenate(sgs))
    res[name] = (xs, el, p)
    print(f"{name}: sweep {ts:.3f} s, loss+grad {tg:.3f} s, acc {float(acc):.2f}, sampled E {Em:.4f} +- {err:.4f}, <s> {s:.3f}, "
          f"grad finite {bool(jnp.all(jnp.isfinite(jax.flatten_util.ravel_pytree(g)[0])))}", flush=True)
# same configurations (from the f64 chain) evaluated in both precisions
xs = res["f64"][0]
e64, s64, l64 = jax.vmap(res["f64"][1], in_axes=(None, 0))(p64, xs)
e32, s32, l32 = jax.vmap(res["f32"][1], in_axes=(None, 0))(c32(p64), xs.astype(jnp.float32))
d = np.abs(np.asarray(e32, np.float64) - np.asarray(e64))
print(f"same configs: |dE_L| median {np.median(d):.2e} p99 {np.percentile(d, 99):.2e} max {d.max():.2e}; "
      f"sign flips {int(np.sum(np.asarray(s32) != np.asarray(s64)))}/{len(d)}; |d log|O|| max {np.abs(np.asarray(l32, np.float64) - np.asarray(l64)).max():.2e}")
