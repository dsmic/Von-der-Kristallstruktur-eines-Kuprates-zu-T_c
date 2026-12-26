"""Exact test of vafqmc_rho.make_rho_factors (canonical, field early / late): ring of 6 sites, 3+3 electrons, one layer (two kinetic steps), all 2^12 field configurations, against E(A, g) at finite A and g."""
import os; os.environ["VAFQMC_QR"] = "0"
import numpy as np, jax, jax.numpy as jnp
jax.config.update("jax_enable_x64", True)
from vafqmc import hopping, propagate
from vafqmc_mf import make_builder
from vafqmc_rho import make_rho_factors, make_rho_factor
U = 8.; hop = lambda A: hopping(6, 1, 0., 0., A=A); X = jnp.asarray((((np.arange(1 << 12)[:, None] >> np.arange(12)) & 1) * 2. - 1).reshape(-1, 2, 1, 6))
_, B = make_builder(6, 1, 3, 3, U, 1, .5); th = dict(alpha=jnp.array([.9, 0., 0., .2]), alpha0=jnp.array([0., 0., .4]), w=jnp.zeros(1), c=jnp.array(.97)); p0 = B(th); dp = B.dA(th, "x")
d = 1e-4; h = hop(0.); dh = (hop(d) - hop(-d)) / (2 * d); d2h = (hop(1e-3) - 2 * hop(0.) + hop(-1e-3)) / 1e-6; G = np.array([[1., .2], [0., .8]])
Y = np.asarray(jax.jit(jax.vmap(lambda x: make_rho_factors(h, dh, d2h, U, G)(p0, dp, x)))(X))
def ens(p, hA):
    def one(xx):
        l = 0.; M = []
        for (R, *_), (L, *_) in zip(propagate(p, xx[1]), propagate(p, xx[0])): Lh = L.conj().T; O = Lh @ R; s, ld = jnp.linalg.slogdet(O); l = l + ld + jnp.log(s + 0j); M.append(R @ jnp.linalg.solve(O, Lh))
        return l, sum(jnp.sum(hA * m.T) for m in M) + U * jnp.sum(jnp.diag(M[0]) * jnp.diag(M[1]))
    return map(np.asarray, jax.jit(jax.vmap(one))(X))
l, e = ens(p0, h); m0 = l.real.max(); w = np.exp(l - m0); av = lambda t: np.sum(np.real(w * t)) / np.sum(np.real(w)); E0 = av(e); K = av(Y[:, 3]); b = np.array([av(Y[:, 5]), av(Y[:, 6])]); q = [av(Y[:, 7 + 3 * i]) - E0 * av(Y[:, 8 + 3 * i]) for i in range(3)]; H = np.array([[q[0], q[1]], [q[1], q[2]]])
def E(A, g):
    p = dict(p0, Ti=jnp.asarray(g @ G)[:, None, None, None] * jnp.imag(dp["T"]), phi_up_i=g[0] * jnp.imag(dp["phi_up"]), phi_dn_i=g[0] * jnp.imag(dp["phi_dn"])); l, e = ens(p, hop(A)); w = np.exp(l - m0); return np.real(np.sum(w * e) / np.sum(w))
for A, g in ((1., np.array([1., 1.])), (1., np.array([4., .3])), (0., np.array([1., -1.])), (0., np.array([1., 0.]))):
    D2 = lambda t: (E(t * A, t * g) - 2 * E0 + E(-t * A, -t * g)) / t ** 2; num = (4 * D2(.01) - D2(.02)) / 3; ex = K * A * A + 2 * A * b @ g + g @ H @ g; print(f"A {A} g {g}: samples {ex:.7f} direct {num:.7f}"); assert abs(ex - num) < 1e-5 * max(1, abs(ex))
assert abs(b).min() > 1e-3 and abs(H).min() > 1e-3; print("b", b, "H", H.ravel()); print("ok")
