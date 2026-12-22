"""Splits the reweighting average of a number-projected Nambu state (sampled with the unprojected weight |w0|) into its parts, on the same samples:
  <s> = Re<w_p / |w0|>  (what vafqmc_par.py prints) = <r> * s_p,   r = |w_p| / |w0| (magnitude, no cancellation),  s_p = Re sum w_p / sum |w_p| (sign of the projected
  ensemble, what --psample would give);  also <s> = s_0 * P(N0) with the sign s_0 of the unprojected state and the probability P(N0) of the sector N0;
  n_eff / n = <r>^2 / <r^2> (loss by unequal weights) and the energy error with blocks over chains.
Usage (in code/): JAX_PLATFORMS=cpu VAFQMC_QR=2 python diag_sign_parts.py PKL Lx Ly N0 U tp tsx tsy [chains=64] [burn=40] [meas=60] [every=4] [Nq=16] [tau=0.5] [L=4]"""
import os, sys, pickle, time
nd = 16; os.environ["XLA_FLAGS"] = f"--xla_force_host_platform_device_count={nd}"; os.environ.setdefault("JAX_PLATFORMS", "cpu"); os.environ.setdefault("VAFQMC_QR", "2")
import numpy as np, jax, jax.numpy as jnp
jax.config.update("jax_enable_x64", True)
import vafqmc_nambu as vn
from vafqmc import hopping
a = sys.argv; Lx, Ly, N0 = map(int, a[2:5]); U, tp, sx, sy = map(float, a[5:9]); g = lambda i, d: type(d)(a[i]) if len(a) > i else d
ch, burn, meas, every, Nq, tau, L = g(9, 64), g(10, 40), g(11, 60), g(12, 4), g(13, 16), g(14, .5), g(15, 4); N = Lx * Ly; A, Ay = 2 * np.pi * sx / Lx, 2 * np.pi * sy / Ly
par = jax.tree_util.tree_map(jnp.asarray, pickle.load(open(a[1], "rb"))); _, B = vn.nambu_builder(Lx, Ly, N0, U, L, tau, tp, 0.0, False, A, Ay=Ay, wind=(int(np.round(2 * sx)), int(np.round(2 * sy))))
h = hopping(Lx, Ly, tp, 0.0, A=A, Ay=Ay); p = jax.tree_util.tree_map(lambda x: x.astype(jnp.float32), B(par)); h = h.astype(np.complex64)
e0 = vn.make_funcs(h, U, 0.0, None)[0]; ep = vn.make_proj(h, U, N0, Nq); sw = vn.make_sweep()
devs = jax.devices(); nd = len(devs); nn = ch // nd
def one(p, x): el, ph, lw = ep(p, x); el0, ph0, lw0 = e0(p, x); return el, ph, lw - lw0, el0, ph0
F = jax.pmap(lambda p, x: jax.vmap(lambda y: one(p, y))(x), in_axes=(None, 0)); S = jax.pmap(lambda k, p, x: sw(k, p, x), in_axes=(0, None, 0))
key = jax.random.PRNGKey(1); x = jnp.where(jax.random.bernoulli(key, .5, (nd, nn, 2, L, N)), 1.0, -1.0).astype(jnp.float32); R = []; t0 = time.time()
for t in range(burn + meas * every):
    key, k = jax.random.split(key); x, _ = S(jax.random.split(k, nd), p, x)
    if t >= burn and (t - burn) % every == every - 1: R.append([np.asarray(v).reshape(-1) for v in F(p, x)])
el, ph, dl, el0, ph0 = [np.stack([r[i] for r in R]).astype(complex) for i in range(5)]; r = np.exp(dl.real); w = ph * r   # (meas, chains)
def jk(f, nb=16):
    b = np.array_split(np.arange(el.shape[1]), nb); al = np.arange(el.shape[1]); v = f(al); j = np.array([f(np.setdiff1d(al, q)) for q in b]); return v, np.sqrt((nb - 1) * j.var())
out = {"<s> = Re<w_p/|w0|>": lambda c: w[:, c].real.mean(), "<r> = <|w_p|/|w0|>": lambda c: r[:, c].mean(), "s_p (sign of the projected ensemble)": lambda c: w[:, c].real.mean() / r[:, c].mean(),
       "n_eff/n = <r>^2/<r^2>": lambda c: r[:, c].mean() ** 2 / (r[:, c] ** 2).mean(), "s_0 (sign without projection)": lambda c: ph0[:, c].real.mean(), "P(N0) = <s>/s_0": lambda c: w[:, c].real.mean() / ph0[:, c].real.mean(),
       "E/N projected": lambda c: (w * el)[:, c].real.mean() / w[:, c].real.mean() / N, "E/N unprojected": lambda c: (ph0 * el0)[:, c].real.mean() / ph0[:, c].real.mean() / N}
print(f"{a[1]} {Lx}x{Ly} N0 {N0}: {el.size} samples, {time.time() - t0:.0f} s")
for k_, f in out.items(): v, e = jk(f); print(f"  {k_:40s} {v:9.4f} +- {e:.4f}")
print("  quantiles of r (5, 25, 50, 75, 95 %):", np.quantile(r, [.05, .25, .5, .75, .95]).round(3).tolist())
