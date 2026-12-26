"""Exact test of vafqmc_nambu.make_rho_factors_n (two factors, early and late): ring of 4 sites, two layers (three kinetic steps), all 2^16 field configurations."""
import os; os.environ["VAFQMC_QR"] = "2"
import numpy as np, jax, jax.numpy as jnp
jax.config.update("jax_enable_x64", True)
import vafqmc_nambu as vn
from vafqmc import hopping
U, mu = 8., 1.7; L = 4; N = 4; X = jnp.asarray((((np.arange(1 << 16)[:, None] >> np.arange(16)) & 1) * 2. - 1).reshape(-1, 2, 2, 4))   # ring of 4 sites
hop = lambda A: hopping(4, 1, 0., 0., A=A)
_, B = vn.nambu_builder(4, 1, 4, U, 2, .5, 0., 0.); th = dict(alpha=jnp.array([.9, 0., 0., .1, -1.2, .1]), alpha0=jnp.array([0., 0., .3, -.3, .4]), w=jnp.array([.1, -.1]), c=jnp.array(.97)); p0 = B(th); dp = B.dA(th, "x")
try: h = hop(0.)
except Exception as e: raise SystemExit(e)
d = 1e-4; dh = (hop(d) - hop(-d)) / (2 * d); d2h = (hop(1e-3) - 2 * hop(0.) + hop(-1e-3)) / 1e-6; G = np.array([[1., .5, 0.], [0., .5, 1.]])
Y = np.asarray(jax.jit(jax.vmap(lambda x: vn.make_rho_factors_n(h, dh, d2h, U, G)(p0, dp, x)))(X)); f1 = np.asarray(jax.jit(jax.vmap(lambda x: jnp.stack(vn.make_rho_factor_n(h, dh, d2h, U)(p0, dp, x))))(X))
def ens(p, hA): e, ph, lw = map(np.asarray, jax.jit(jax.vmap(vn.make_funcs(hA, U, mu)[4], (None, 0)))(p, X)); return e, ph, lw
e, ph, lw = ens(p0, h); m0 = lw.max(); w = ph * np.exp(lw - m0); av = lambda t: np.sum(np.real(w * t)) / np.sum(np.real(w)); O0 = av(e); K = av(Y[:, 3]); b = np.array([av(Y[:, 5 + k]) for k in range(2)]); q = [av(Y[:, 7 + 3 * i]) - mu * av(Y[:, 9 + 3 * i]) - O0 * av(Y[:, 8 + 3 * i]) for i in range(3)]; H = np.array([[q[0], q[1]], [q[1], q[2]]])
print("one factor from both estimators:", K + b.sum(), av(f1[:, 0]), " H", H.sum(), av(f1[:, 4]) - mu * av(f1[:, 6]) - O0 * av(f1[:, 5]))
def Om(A, g):
    T = p0["T"] + 1j * p0["Ti"] + jnp.asarray(g @ G)[:, None, None] * dp["T"]; phi = p0["phi"] + 1j * p0["phi_i"] + g[0] * dp["phi"]; p = dict(p0, T=jnp.real(T), Ti=jnp.imag(T), phi=jnp.real(phi), phi_i=jnp.imag(phi)); e, ph, lw = ens(p, hop(A)); w = ph * np.exp(lw - m0); return np.real(np.sum(w * e) / np.sum(w))
for A, g in ((1., np.array([1., 1.])), (1., np.array([4., .3])), (0., np.array([1., -1.])), (0., np.array([1., 0.]))):
    D2 = lambda d: (Om(d * A, d * g) - 2 * O0 + Om(-d * A, -d * g)) / d ** 2; num = (4 * D2(.01) - D2(.02)) / 3; ex = K * A * A + 2 * A * b @ g + g @ H @ g; print(f"A {A} g {g}: samples {ex:.7f} direct {num:.7f}"); assert abs(ex - num) < 1e-4 * max(1, abs(ex))
print("ok")
