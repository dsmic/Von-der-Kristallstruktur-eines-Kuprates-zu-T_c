"""Exact test of the correlated Ising fields (--jfield, p(x) = exp(K sum_<ij> x_i x_j) per layer), 2x2, 2 layers, different K per layer, both ansaetze:
 (1) canonical: energy from the enumeration of all field pairs (local estimator) against the state Psi = sum_x p(x) U(x)|phi> in Fock space;
 (2) Metropolis sweep (canonical, Nambu with a twist) against the enumeration: E, <s> and sum_<ij> x_i x_j in every bra / ket layer.
Usage (in code/): JAX_PLATFORMS=cpu python test_jfield.py"""
import os; os.environ.setdefault("JAX_PLATFORMS", "cpu")
import numpy as np, jax, jax.numpy as jnp
jax.config.update("jax_enable_x64", True)
import vafqmc, vafqmc_nambu as vn
from vafqmc import hopping, make_funcs, propagate, set_field_nb
from vafqmc_ising import make_sweep
from vafqmc_mf import make_builder
U, L, n = 8.0, 2, 2; N = L * L; set_field_nb(L, L, 2); K = jnp.array([[-.12, .2], [.05, -.03]])
bits = ((np.arange(2 ** (2 * n * N))[:, None] >> np.arange(2 * n * N)) & 1) * 2.0 - 1; X = jnp.asarray(bits.reshape(-1, 2, n, N)); nb = [jnp.asarray(b) for b in vafqmc.FIELD_NB]
bonds = lambda x: 0.5 * jnp.sum(x * x[..., nb[0]].sum(-1), -1)                                       # (..., 2, n)
def exact(ef, p):
    el, s, lw = jax.lax.map(lambda x: ef(p, x), X, batch_size=4096); w = jnp.exp(lw - lw.max()); return (jnp.sum(w * s * el) / jnp.sum(w * s)).real, (jnp.sum(w * s) / jnp.sum(w)).real, (w[:, None, None] * bonds(X)).sum(0) / w.sum()
def mc(ef, p, sweep, ch=4096, burn=30, m=150):
    key = jax.random.PRNGKey(1); x = jnp.where(jax.random.bernoulli(key, .5, (ch, 2, n, N)), 1.0, -1.0); f = jax.jit(jax.vmap(lambda x: ef(p, x))); A = []
    for t in range(burn + m):
        key, k = jax.random.split(key); x, _ = sweep(k, p, x)
        if t >= burn: el, s, _ = f(x); A.append(np.concatenate([np.stack([(el * s).real, s.real], 1), np.asarray(bonds(x)).reshape(ch, -1)], 1).mean(0))
    A = np.array(A); b = A.reshape(10, -1, A.shape[1]).mean(1); j = (b.sum(0) - b) / 9; e = j[:, 0] / j[:, 1]; er = lambda v: v.std(0) * 3 ** .5 * 3 ** .5
    return A[:, 0].mean() / A[:, 1].mean(), er(e), A[:, 1].mean(), b[:, 1].std() / 3, A[:, 2:].mean(0).reshape(2, n), b[:, 2:].std(0).reshape(2, n) / 3
def report(name, ex, m):
    z = np.concatenate([[abs(m[0] - ex[0]) / m[1], abs(m[2] - ex[1]) / m[3]], (np.abs(m[4] - ex[2]) / m[5]).ravel()]); print(f"{name}: E exact {ex[0]:.5f}  MC {m[0]:.5f}({m[1]:.5f});  <s> {ex[1]:.4f}  {m[2]:.4f}({m[3]:.4f});  bonds exact {np.asarray(ex[2]).round(3).tolist()} MC {m[4].round(3).tolist()};  max deviation {z.max():.1f} sigma"); assert z.max() < 4.5
h = hopping(L, L, -.2, 0.0); par, B = make_builder(L, L, 1, 2, U, n, .5, -.2, 0.0, False, 0.0, af0=.2, af=.3)
par["alpha"] = par["alpha"].at[0].set(1.1); p = dict(B(par), K=K); ef = make_funcs(h, U, 0.0, None)[0]
ex = exact(ef, p); st = jax.vmap(lambda x: propagate(p, x))(X[:2 ** (n * N) , 0] if False else jnp.asarray((((np.arange(2 ** (n * N))[:, None] >> np.arange(n * N)) & 1) * 2.0 - 1).reshape(-1, n, N)))
(Ru, lu, _), (Rd, ld, _) = st; pr = [(i, j) for i in range(N) for j in range(i)]; I, J = np.array(pr).T
psi = np.einsum("x,xa,xb->ab", np.exp(np.asarray(lu + ld) * np.ones(len(Ru))), np.asarray(Ru)[:, :, 0], np.asarray(Rd[:, I, 0] * Rd[:, J, 1] - Rd[:, J, 0] * Rd[:, I, 1]))   # 1 up, 2 down
H1 = np.asarray(h); H2 = np.zeros((len(pr),) * 2)
for b, (i, j) in enumerate(pr):
    for (s, o, sg) in ((i, j, 1), (j, i, -1)):
        for r in range(N):
            if r != o and H1[r, s]: q = (r, o) if r > o else (o, r); H2[pr.index(q), b] += sg * (1 if r > o else -1) * H1[r, s]
D = np.array([[float(a in q) for q in pr] for a in range(N)]); Hp = H1 @ psi + psi @ H2.T + U * D * psi; Ef = (psi * Hp).sum() / (psi ** 2).sum()
print(f"canonical: E Fock space {Ef:.8f}, enumeration of the field pairs {ex[0]:.8f}"); assert abs(Ef - ex[0]) < 1e-8
report("canonical sweep", ex, mc(ef, p, make_sweep()))
A = 2 * np.pi * .22 / L; par, B = vn.nambu_builder(L, L, 4, U, n, .5, -.2, 0.0, False, A, mu0=-.3, d0=.15); h = hopping(L, L, -.2, 0.0, A=A); ef = vn.make_funcs(h, U, 0.0, None)
ef = ef[0] if isinstance(ef, tuple) else ef; p = dict(B(par), K=K); report("Nambu sweep, twist", exact(ef, p), mc(ef, p, vn.make_sweep()))
print("all tests passed")
