"""Exact test of the estimators of field_response.py: 3x3, one layer, all 2^18 auxiliary-field configurations. The second-order expansion (K, b, H from the samples at A = 0) is compared with
E(A, g) computed directly at finite A and g (weights w(A = 0 state) -> w_g, H -> H(A)). Usage: JAX_PLATFORMS=cpu python test_field_response.py"""
import sys, os, re, pickle, tempfile
import numpy as np
src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "field_response.py")).read(); src = src[:src.index("sw = make_sweep()")]   # definitions only
f = tempfile.mktemp(".pkl"); pickle.dump(dict(alpha=np.array([.9, -.15, .02, .1]), alpha0=np.array([-.2, 0., .3]), w=np.zeros(1), c=np.array(.97)), open(f, "wb"))
sys.argv = ["field_response.py", "3", "3", "5", "5", "8", "-0.2", "0.0", "1", "0.3", f, "x.npz"]; exec(compile(src, "field_response.py", "exec"))
b18 = ((np.arange(1 << 18)[:, None] >> np.arange(18)) & 1) * 2. - 1; X = jnp.asarray(b18.reshape(-1, 2, 1, 9)); lw, e, J, d = jax.jit(vl)(g0, X); W = jnp.exp(jnp.real(lw - lw.real.max())); W = W / W.mean()
acc_ = {}; E0 = float(jnp.sum(W * jnp.cos(lw.imag) * e.real) / jnp.sum(W * jnp.cos(lw.imag)))
for k in range(0, 1 << 18, 1 << 14):
    r = measure(X[k:k + (1 << 14)], E0, W[k:k + (1 << 14)])
    for q, v in r.items(): acc_[q] = acc_.get(q, 0) + np.asarray(v) / 16
q = {k: v / acc_["s"] for k, v in acc_.items()}; print("E0", E0, q["E"], " <s> weight", float(acc_["s"]))
def Edirect(A, g):   # exact expectation value of H(A) in the state g
    hA = jnp.asarray(hopping(Lx, Ly, tp, tpp, A=A) + 0j); global Hc; Hs = Hc; Hc = (hA, Hs[1], Hs[2]); l, ee, _, _ = vl(jnp.asarray(g), X); Hc = Hs; w = jnp.exp(l - lw.real.max()); return float(jnp.real(jnp.sum(w * ee) / jnp.sum(w)))
from vafqmc_rho import make_rho_factor   # the same from the production estimator (one common factor)
dp = {k: v + 0j for k, v in dA.items()}; rf = make_rho_factor(h0, dh, d2h, U); Y = np.concatenate([np.asarray(jax.jit(jax.vmap(lambda x: jnp.stack(rf(p0, dp, x))))(X[k:k + (1 << 14)])) for k in range(0, 1 << 18, 1 << 14)])
sw_ = np.asarray(W * jnp.exp(1j * lw.imag)); av = lambda t: np.sum(np.real(sw_ * t)) / np.sum(np.real(sw_)); f1 = np.array([av(Y[:, 3]), av(Y[:, 0]) - av(Y[:, 3]), av(Y[:, 4]) - E0 * av(Y[:, 5])]); f2 = np.array([q["K"], q["b"] @ gP, gP @ q["H"] @ gP])
print("make_rho_factor against field_response (K, b, H):", f1, f2); assert abs(f1 - f2).max() < 1e-8
rng = np.random.default_rng(1); mx = 0
for t in range(6):
    g = gP.copy() if t == 0 else rng.standard_normal(P) * (1. if t % 2 else .3); A = [1., 0., 1., 0., 1., .5][t]; ex = q["K"] * A * A + 2 * A * q["b"] @ g + g @ q["H"] @ g
    D2 = lambda h: (Edirect(h * A, h * g) - 2 * E0 + Edirect(-h * A, -h * g)) / h ** 2
    num = (4 * D2(.01) - D2(.02)) / 3; mx = max(mx, abs(num - ex) / abs(ex)); print(f"direction {t}: from samples at A = 0 {ex:.7f}   finite difference {num:.7f}")
print("largest relative deviation", f"{mx:.1e}"); assert mx < 1e-5
