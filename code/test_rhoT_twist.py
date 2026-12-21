"""U = 0 check of the transverse stiffness estimator (mode m, twisted base): Slater state (Delta = 0, mu0 in the gap) vs exact free-fermion
linear response 2 (dia + para)/(4 N f2) with modulated vertex at the same twist (as code/free_transverse.py, complex twisted h)."""
import sys, os, numpy as np, jax, jax.numpy as jnp
jax.config.update("jax_enable_x64", True)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import vafqmc_nambu as vn
from vafqmc import hopping
from vafqmc_rho import hop_derivs
L, Nsp, tp, sx, sy = 8, 26, -0.2, 0.13, 0.21
A, Ay = 2 * np.pi * sx / L, 2 * np.pi * sy / L
for ddir in ("x", "y"):
    for m in (0, 1, 2):
        h0, dh, d2h = hop_derivs(L, L, tp, 0.0, ddir=ddir, m=m, A=A, Ay=Ay)
        e, v = np.linalg.eigh(h0); occ, un = v[:, :Nsp], v[:, Nsp:]
        dia = np.real(np.trace(occ.conj().T @ d2h @ occ)); M = un.conj().T @ dh @ occ
        para = 2 * np.sum(np.abs(M) ** 2 / (e[None, :Nsp] - e[Nsp:, None]))
        f2 = 1.0 if m == 0 else 0.5; exact = 2 * (dia + para) / (4 * L * L * f2)
        mu0 = 0.5 * (e[Nsp - 1] + e[Nsp])
        th, b = vn.nambu_builder(L, L, 2 * Nsp, 0.0, 2, 0.5, tp, 0.0, False, A, mu0=mu0, d0=0.0, af0=0.0, Ay=Ay)
        rl = vn.make_rho_local_n(jnp.asarray(dh), jnp.asarray(d2h), None)
        x = jnp.asarray(np.where(np.random.default_rng(1).random((2, 2, L * L)) < 0.5, 1.0, -1.0))
        X, J, dl = rl(b(th), b.dA(th, ddir, m), x)
        est = (complex(X).real - complex(J).real * complex(dl).real) / (4 * L * L * f2)
        print(f"{ddir} m={m}: estimator {est:+.10f}  exact free {exact:+.10f}  |diff| {abs(est - exact):.1e}")
