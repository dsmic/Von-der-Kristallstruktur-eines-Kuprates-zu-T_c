"""Sweep check (detailed balance) for the Nambu Metropolis sweep, repulsive and attractive U: exact sum over all Ising field
configurations of a 2x2 cluster (n = 2 layers, bra and ket: 16 fields, 65536 configurations) vs Monte Carlo average with the sweep."""
import sys, itertools, numpy as np, jax, jax.numpy as jnp
jax.config.update("jax_enable_x64", True)
sys.path.insert(0, ".")
import vafqmc_nambu as vn
from vafqmc import hopping
for U, mu in ((4.0, 0.5), (-4.0, -0.5)):
    Lx = Ly = 2; N = 4; n = 2
    h = hopping(Lx, Ly, -0.2, 0.1)
    th, b = vn.nambu_builder(Lx, Ly, N, U, n, 0.8, -0.2, 0.1, False, 0.0, mu0=0.1, d0=0.3, af0=0.1)
    th = dict(th); th["alpha"] = th["alpha"].at[5].set(0.2)
    p = b(th)
    _, _, _, logdens, eloc_gc = vn.make_funcs(h, U, mu, None)
    allx = np.array(list(itertools.product([-1.0, 1.0], repeat=2 * n * N))).reshape(-1, 2, n, N)
    f = jax.jit(jax.vmap(lambda xx: eloc_gc(p, xx)))
    els, phs, lws = [], [], []
    for k in range(0, len(allx), 4096):
        e, ph, lw = f(jnp.asarray(allx[k:k + 4096])); els.append(np.asarray(e)); phs.append(np.asarray(ph)); lws.append(np.asarray(lw))
    el, ph, lw = map(np.concatenate, (els, phs, lws))
    w = np.exp(lw - lw.max())
    E_exact = np.real(np.sum(w * ph * el) / np.sum(w * ph)); s_exact = np.sum(w * ph).real / np.sum(w)
    sweep = vn.make_sweep(); key = jax.random.PRNGKey(0)
    C = 512; xs = jnp.asarray(np.where(np.random.default_rng(1).random((C, 2, n, N)) < 0.5, 1.0, -1.0))
    for _ in range(50): key, k = jax.random.split(key); xs, acc = sweep(k, p, xs)
    A = B = 0.0; blk = []
    for t in range(400):
        key, k = jax.random.split(key); xs, acc = sweep(k, p, xs)
        e, ph_, lw_ = f(xs); a_ = np.sum(np.real(np.asarray(e) * np.asarray(ph_))); b_ = np.sum(np.real(np.asarray(ph_)))
        blk.append((a_, b_))
    blk = np.array(blk).reshape(40, 10, 2).sum(1); Em = blk[:, 0].sum() / blk[:, 1].sum()   # bins of 10 sweeps (autocorrelation)
    jk = np.array([(blk[:, 0].sum() - blk[i, 0]) / (blk[:, 1].sum() - blk[i, 1]) for i in range(len(blk))])
    err = np.sqrt((len(blk) - 1) * np.mean((jk - jk.mean()) ** 2))
    print(f"U={U}: exact E = {E_exact:.5f} (sign {s_exact:.4f})   MC (sweep) E = {Em:.5f} +- {err:.5f}   -> {(Em - E_exact)/err:+.1f} sigma, acc {float(acc):.2f}", flush=True)
