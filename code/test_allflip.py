"""Test of --allflip: ring of 6 sites, one layer, all 2^12 field configurations. log pi(x) is compared with the sum over all one-flip neighbours, the distribution of the sampled configurations with pi(x) (chi^2), the reweighted energy with the enumeration;
canonical (3+3 electrons) and Nambu (BCS state). Usage: JAX_PLATFORMS=cpu python test_allflip.py"""
import os; os.environ["VAFQMC_QR"] = "2"
import numpy as np, jax, jax.numpy as jnp
jax.config.update("jax_enable_x64", True)
from vafqmc import hopping, make_funcs
import vafqmc_ising as vi, vafqmc_nambu as vn
from vafqmc_mf import make_builder
U = 8.; h = hopping(6, 1, 0., 0.); bits = (np.arange(1 << 12)[:, None] >> np.arange(12)) & 1; X = jnp.asarray((bits * 2. - 1).reshape(-1, 2, 1, 6))
_, B = make_builder(6, 1, 3, 3, U, 1, .3); pc = B(dict(alpha=jnp.array([.9, 0., 0., .2]), alpha0=jnp.array([0., 0., .4]), w=jnp.zeros(1), c=jnp.array(1.)))
_, Bn = vn.nambu_builder(6, 1, 6, U, 1, .3, 0., 0.); pn = Bn(dict(alpha=jnp.array([.9, 0., 0., .1, -1., .2]), alpha0=jnp.array([0., 0., .3, -.2, .5]), w=jnp.zeros(1), c=jnp.array(1.)))
ec = make_funcs(h, U); ec = ec[0] if isinstance(ec, tuple) else ec
for nm, p, ld, sw, el in (("canonical", pc, vi.make_logdens_allflip(), vi.make_sweep(), None), ("Nambu", pn, vn.make_logdens_allflip(), vn.make_sweep(), vn.make_funcs(h, U)[0])):
    if el is None:
        from vafqmc import propagate
        def el(p, xx):
            l = 0.; s = 1.; M = []
            for (R, lr, _), (L, ll, _) in zip(propagate(p, xx[1]), propagate(p, xx[0])): Lh = L.conj().T; O = Lh @ R; sg, d = jnp.linalg.slogdet(O); l = l + d + lr + ll; s = s * sg; M.append(R @ jnp.linalg.solve(O, Lh))
            return sum(jnp.sum(h * m.T) for m in M) + U * jnp.sum(jnp.diag(M[0]) * jnp.diag(M[1])), s, l
    e, s, l = (np.asarray(t) for t in jax.jit(jax.vmap(el, (None, 0)))(p, X)); lp = np.asarray(jax.jit(jax.vmap(ld, (None, 0)))(p, X)); aw = np.exp(l - lp.max()); nb = sum(aw[np.arange(4096) ^ (1 << i)] for i in range(12)) + aw; dv = np.max(np.abs(np.log(nb) - (lp - lp.max()))); assert dv < 1e-8; w = np.real(s) * aw; pi = np.exp(lp - lp.max()); E = np.sum(w * np.real(e)) / w.sum(); P = pi / pi.sum()
    rng = np.random.default_rng(5); n = 4096; key = jax.random.PRNGKey(3); xs = X[np.random.default_rng(0).integers(0, 4096, n)]; cnt = np.zeros(4096); num = []
    for t in range(420):
        key, k = jax.random.split(key); xs, acc = sw(k, p, xs)
        if t >= 20: ys = np.array(xs).reshape(n, 12); f = rng.integers(0, 13, n); c = np.where(f < 12)[0]; ys[c, f[c]] *= -1; ix = ((ys > 0) @ (1 << np.arange(12))).astype(int); cnt += np.bincount(ix, minlength=4096); num.append([np.sum((w / pi)[ix] * np.real(e)[ix]), np.sum((w / pi)[ix])])
    num = np.array(num); Em = num[:, 0].sum() / num[:, 1].sum(); d = np.std([(num[:, 0].sum() - a) / (num[:, 1].sum() - b) for a, b in num]) * np.sqrt(len(num) - 1); T = cnt.sum(); ok = P * T > 10
    chi = np.sum((cnt - P * T)[ok] ** 2 / (P * T)[ok]) / ok.sum(); print(f"{nm}: <s> of |w| {w.sum() / np.abs(w).sum():.3f}; chi^2 per bin {chi:.3f} ({ok.sum()} bins, {T:.0f} samples); E exact {E:.5f}, sampled {Em:.5f} +- {d:.5f}; acc {float(acc):.2f}; largest |log pi - sum over neighbours| {dv:.1e}")
    assert abs(Em - E) < 4 * d and chi < 2.5
print("ok")
