"""Exactness test of vafqmc_nambu.make_sweep_proj (sampling with |w_proj|) against full enumeration of the Ising fields.
Tiny system (default 4x2, L = 1 layer -> 2 x 1 x 8 = 16 fields, 65536 configurations), generic parameters (propagator pairing on).
Exact: E = sum_x w_proj(x) E_L(x) / sum_x w_proj(x) (complex weights incl. the scalar HS factor). Sampled: <Re(E_L s)>/<Re s>,
s = phase of w_proj, x ~ |w_proj|; also the reweighted estimator from the unprojected sweep for comparison.
usage: VAFQMC_QR=1 python test_psample.py [Lx Ly N0 Nq chains sweeps]"""
import sys, os, itertools, time
import numpy as np, jax, jax.numpy as jnp
jax.config.update("jax_enable_x64", True)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from vafqmc import hopping
import vafqmc_nambu as vn

Lx, Ly, N0, Nq = (int(t) for t in (sys.argv[1:5] if len(sys.argv) > 4 else (4, 2, 6, 4)))
nch = int(sys.argv[5]) if len(sys.argv) > 5 else 256; nsw = int(sys.argv[6]) if len(sys.argv) > 6 else 400
U, tau, L = 4.0, 0.5, 1
N = Lx * Ly
TW = float(os.environ.get("TW", "0"))
theta, build = vn.nambu_builder(Lx, Ly, N0, U, L, tau, -0.1, 0.05, False, TW, mu0=-0.3, d0=0.3, af0=0.05)
theta = dict(theta); theta["alpha"] = jnp.array([1.3, -0.2, 0.1, 0.1, -0.2, 0.25]); theta["c"] = jnp.array(1.3)
p = build(theta)
h = jnp.asarray(hopping(Lx, Ly, -0.1, 0.05, A=TW))
ep = vn.make_proj(h, U, N0, Nq)
_, _, _, logdens_n, _ = vn.make_funcs(h, U, 0.0, None)

# exact enumeration
nf = 2 * L * N
allx = np.array(list(itertools.product([-1.0, 1.0], repeat=nf))).reshape(-1, 2, L, N)
f = jax.jit(jax.vmap(lambda xx: ep(p, xx)))
E, ph, lw = [], [], []
for c in np.array_split(allx, 64):
    e_, ph_, lw_ = f(jnp.asarray(c)); E.append(np.asarray(e_)); ph.append(np.asarray(ph_)); lw.append(np.asarray(lw_))
E, ph, lw = np.concatenate(E), np.concatenate(ph), np.concatenate(lw)
w = ph * np.exp(lw - lw.max())
E_ex = np.sum(w * E) / np.sum(w)
s_ex = np.abs(np.sum(w)) / np.sum(np.abs(w))
print(f"{Lx}x{Ly} N0={N0} Nq={Nq} L={L} QR={vn.QR}: exact projected E = {E_ex.real:.6f} (Im {E_ex.imag:.1e}), <s> under |w_proj| = {s_ex:.4f}", flush=True)
# exact distribution check helpers: probability of the first field = +1 under |w_proj|
pw = np.abs(w) / np.sum(np.abs(w)); p1_ex = np.sum(pw[allx[:, 0, 0, 0] > 0])

for name, sw, lwfun in (("projected sweep K=" + os.environ.get("KD", "0"), vn.make_sweep_proj(N0, Nq, cchunk=64, K=int(os.environ.get("KD", "0"))), None),
                        ("unprojected sweep + reweighting", vn.make_sweep(), jax.jit(jax.vmap(lambda xx: logdens_n(p, xx))))):
    key = jax.random.PRNGKey(int(os.environ.get("SEED", "3"))); key, k = jax.random.split(key)
    xs = jnp.where(jax.random.bernoulli(k, 0.5, (nch, 2, L, N)), 1.0, -1.0)
    t0 = time.time(); num, den, n1, cnt = 0.0, 0.0, 0.0, 0
    blocks = []
    for it in range(nsw):
        key, k = jax.random.split(key); xs, acc = sw(k, p, xs)
        if it < 50: continue
        e_, ph_, lw_ = f(xs); e_, ph_, lw_ = np.asarray(e_), np.asarray(ph_), np.asarray(lw_)
        rw = np.ones(nch) if lwfun is None else np.exp(lw_ - np.asarray(lwfun(xs)))
        a_ = np.real(e_ * ph_) * rw; b_ = np.real(ph_) * rw
        blocks.append((a_.sum(), b_.sum())); n1 += np.sum(np.asarray(xs)[:, 0, 0, 0] > 0); cnt += nch
    A = np.array(blocks); nb = 20; Ab = A[: len(A) // nb * nb].reshape(nb, -1, 2).sum(1)
    est = Ab[:, 0].sum() / Ab[:, 1].sum(); jk = [(Ab[:, 0].sum() - Ab[i, 0]) / (Ab[:, 1].sum() - Ab[i, 1]) for i in range(nb)]
    err = np.sqrt((nb - 1) * np.var(jk))
    print(f"{name:34s}: E = {est:.6f} +- {err:.6f}  (exact {E_ex.real:.6f}, {abs(est - E_ex.real) / err:.1f} sigma)  acc {float(acc):.2f}  "
          f"P(x0=+1) {n1 / cnt:.4f} (exact under |w_proj| {p1_ex:.4f})  <s rw> {A[:, 1].sum() / cnt:.4f}  ({time.time() - t0:.0f}s)", flush=True)
