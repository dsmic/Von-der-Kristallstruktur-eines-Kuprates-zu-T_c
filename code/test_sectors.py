"""Check of vafqmc_nambu.make_rho_local_n(sectors=...): the sector-resolved channels of single random field configurations against the unprojected and the
number-projected estimators (energy, current, l', l' J + J'), and the sum over all sectors against the unprojected channel. float64, base twists 0, pi and general.
Usage: cd code; JAX_PLATFORMS=cpu python test_sectors.py"""
import sys, numpy as np, jax, jax.numpy as jnp
jax.config.update("jax_enable_x64", True); sys.path.insert(0, ".")
import vafqmc_nambu as vn
from vafqmc_rho import hop_derivs
rng = np.random.default_rng(3)
for Lx, Ly, sx, m in ((4, 2, 0.0, 0), (4, 4, -0.5, 1), (4, 2, 0.2, 0)):
    Ns = Lx * Ly; U, tp, n = 8.0, -0.2, 2; A = 2 * np.pi * sx / Lx; Nq = Ns + 1; Nl = list(range(0, 2 * Ns + 1, 2))
    th = {"alpha": jnp.array([1.2, -0.3, 0.0, -0.05, -2.0, -0.1]), "alpha0": jnp.array([-0.2, 0.0, 0.15, -0.7, 0.4]), "w": jnp.array([0.1, -0.1]), "c": jnp.array(1.1)}
    b = vn.nambu_builder(Lx, Ly, Ns, U, n, 0.5, tp, 0.0, False, A, wind=(int(np.round(2 * sx)), 0))[1]; p, dp = b(th), b.dA(th, "x" if m == 0 else "y", m)
    h, dh, d2h = hop_derivs(Lx, Ly, tp, 0.0, ddir="x" if m == 0 else "y", m=m, A=A); f = vn.make_rho_local_n(dh, d2h, sectors=(Nl, Nq, h, U)); g = vn.make_funcs(h, U); err = 0; es = 0
    for _ in range(4):
        x = jnp.asarray(rng.choice([-1.0, 1.0], (2, n, Ns))); F = np.asarray(f(p, dp, x)); X, J, l = (complex(t) for t in vn.make_rho_local_n(dh, d2h)(p, dp, x)); e, ph, lw = g[0](p, x)
        R = [np.array([1, J, l, X, complex(e)]) * complex(ph)]
        for N in Nl:
            X, J, l = (complex(t) for t in vn.make_rho_local_n(dh, d2h, (N, Nq))(p, dp, x)); e, ph, lp = vn.make_proj(h, U, N, Nq)(p, x); w = complex(ph) * np.exp(float(lp - lw)); R.append(np.array([1, J, l, X, complex(e)]) * w)
        sc = np.abs(np.array(R)).max(0); err = max(err, (np.abs(F - np.array(R)) / sc).max()); es = max(es, (np.abs(F[1:].sum(0) - F[0]) / sc).max())
    print(f"{Lx}x{Ly} twist {sx} mode {m}: channels against the separate estimators {err:.0e}, sum over the sectors against unprojected {es:.0e}"); assert err < 1e-9 and es < 1e-9
