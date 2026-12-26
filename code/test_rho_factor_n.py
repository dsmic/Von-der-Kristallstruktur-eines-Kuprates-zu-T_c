"""Exact test of vafqmc_nambu.make_rho_factor_n: 3x3, one layer, all 2^18 field configurations, d-wave BCS state with number fluctuations, periodic and one antiperiodic boundary: K, b, H from
the samples at A = 0 against <H(A) - mu N> computed directly in the state with the field g A. Usage: JAX_PLATFORMS=cpu python test_rho_factor_n.py"""
import os; os.environ["VAFQMC_QR"] = "2"
import numpy as np
import jax, jax.numpy as jnp
jax.config.update("jax_enable_x64", True)
import vafqmc_nambu as vn
from vafqmc_rho import hop_derivs
from vafqmc import hopping
U, tp, tpp, mu = 8., -.2, 0., 1.7; X = jnp.asarray((((np.arange(1 << 18)[:, None] >> np.arange(18)) & 1) * 2. - 1).reshape(-1, 2, 1, 9))
for sx in (-.5, 0., .2):   # 0.2: general twist, first derivatives do not vanish
    A0 = 2 * np.pi * sx / 3; _, B = vn.nambu_builder(3, 3, 10, U, 1, .3, tp, tpp, A=A0, wind=(int(np.round(2 * sx)), 0))
    th = dict(alpha=jnp.array([.9, -.15, .02, .1, -1.5, .1]), alpha0=jnp.array([-.2, 0., .3, -.3, .4]), w=jnp.zeros(1), c=jnp.array(.97)); p0 = B(th)
    for dd in "xy":
        dp = B.dA(th, dd); h0, dh, d2h = hop_derivs(3, 3, tp, tpp, ddir=dd, A=A0); rl = jax.jit(jax.vmap(lambda x: jnp.stack(vn.make_rho_factor_n(h0, dh, d2h, U)(p0, dp, x))))
        ch = [slice(k, k + (1 << 14)) for k in range(0, 1 << 18, 1 << 14)]; Y = np.concatenate([np.asarray(rl(X[c])) for c in ch]); el0 = vn.make_funcs(h0, U)[0]
        def ens(p, hA): f = jax.jit(jax.vmap(vn.make_funcs(hA, U, mu)[4], (None, 0))); o = [f(p, X[c]) for c in ch]; e, ph, lw = (np.concatenate([np.asarray(t[i]) for t in o]) for i in range(3)); return e, ph, lw
        e, ph, lw = ens(p0, h0); m0 = lw.max(); w = ph * np.exp(lw - m0); av = lambda t: np.sum(np.real(w * t)) / np.sum(np.real(w)); O0 = av(e); K = av(Y[:, 3]); l1 = av(Y[:, 2]); b = av(Y[:, 0]) - K - av(Y[:, 1]) * l1; H = av(Y[:, 4]) - mu * av(Y[:, 6]) - O0 * av(Y[:, 5]) - 2 * l1 * (av(Y[:, 8]) - mu * av(Y[:, 9]) - O0 * l1)
        assert abs(av(Y[:, 1])) < 1e-9 or sx == .2
        def Om(A, g):
            T = p0["T"] + 1j * p0["Ti"] + g * dp["T"]; phi = p0["phi"] + 1j * p0["phi_i"] + g * dp["phi"]; p = dict(p0, T=jnp.real(T), Ti=jnp.imag(T), phi=jnp.real(phi), phi_i=jnp.imag(phi))
            hA = hopping(3, 3, tp, tpp, **({"A": A0 + A} if dd == "x" else {"A": A0, "Ay": A})); e, ph, lw = ens(p, hA); w = ph * np.exp(lw - m0); return np.real(np.sum(w * e) / np.sum(w))
        for A, g in ((1., 1.), (1., 1.6), (0., 1.)):
            D2 = lambda d: (Om(d * A, d * g) - 2 * O0 + Om(-d * A, -d * g)) / d ** 2; num = (4 * D2(.01) - D2(.02)) / 3; ex = K * A * A + 2 * A * g * b + g * g * H
            print(f"boundary {sx} direction {dd} A {A} g {g}: samples {ex:.7f}  direct {num:.7f}   (K {K:.3f} b {b:.3f} H {H:.3f}, <N> {av(Y[:, 7]):.3f}, <s> {np.sum(np.real(w)) / np.sum(np.abs(w)):.3f})"); assert abs(ex - num) < 1e-5 * max(1, abs(ex))
print("ok")
