"""Exact check (U = 0, d-wave BCS, projected and unprojected) of the stiffness estimator around a twisted base:
d<J>/dA from make_rho_local_n at base (A, Ay) vs central finite difference of <J>_A (fixed theta, state rebuilt at A +- d)."""
import sys, os, numpy as np, jax, jax.numpy as jnp
jax.config.update("jax_enable_x64", True)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import vafqmc_nambu as vn
from vafqmc_rho import hop_derivs
L, N0, sx, sy = 6, 24, 0.13, 0.21
x = jnp.asarray(np.where(np.random.default_rng(2).random((2, 2, L * L)) < 0.5, 1.0, -1.0))
for proj in (None, (N0, 13)):
    def J_at(A, Ay, ddir):
        th, b = vn.nambu_builder(L, L, N0, 0.0, 2, 0.5, -0.2, 0.05, False, A, mu0=-0.5, d0=0.3, af0=0.0, Ay=Ay)
        h0, dh, d2h = hop_derivs(L, L, -0.2, 0.05, ddir=ddir, A=A, Ay=Ay)
        rl = vn.make_rho_local_n(jnp.asarray(dh), jnp.asarray(d2h), proj)
        p = b(th); X, J, dl = rl(p, b.dA(th, ddir, 0), x)
        return p, complex(X), complex(J), complex(dl)
    A0, Ay0 = 2 * np.pi * sx / L, 2 * np.pi * sy / L; d = 1e-4
    for ddir in ("x", "y"):
        _, X, J, dl = J_at(A0, Ay0, ddir)
        est = X.real - J.real * dl.real          # single configuration at U = 0 (weight 1, real normalisation)
        sh = (lambda s_: (A0 + s_, Ay0)) if ddir == "x" else (lambda s_: (A0, Ay0 + s_))
        Jp = J_at(*sh(d), ddir)[2]; Jm = J_at(*sh(-d), ddir)[2]
        fd = (Jp.real - Jm.real) / (2 * d)
        print(f"proj={proj} d{ddir}: estimator {est:.10f}  finite diff {fd:.10f}  |diff| {abs(est - fd):.1e}   <J> {J.real:+.6f}  Im(X) {X.imag:.1e}", flush=True)
