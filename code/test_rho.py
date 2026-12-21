"""Checks for vafqmc_rho.py (float64, CPU): (1) hop_derivs vs hopping(A); (2) build.dA vs finite differences of the twisted builder
(T directly, phi via the gauge-invariant projector); (3) per-sample X = l' J_L + J_L' (jvp) vs central finite differences of the
existing twisted code path (make_builder(A=+-d) + make_funcs(h(A), dh(A)).jloc)."""
import sys, numpy as np, jax, jax.numpy as jnp
jax.config.update("jax_enable_x64", True)
sys.path.insert(0, ".")
from vafqmc import hopping, make_funcs, get_T, get_phis
from vafqmc_mf import make_builder
from vafqmc_rho import hop_derivs, make_rho_local

Lx, Ly, Nu, Nd, U, n, tau, tp, tpp = 8, 6, 20, 20, 8.0, 4, 0.5, -0.19, 0.18
bc = dict(apbcx=True, apbcy=True)
rng = np.random.default_rng(3)
for stripe in (0, 4):
    kw = dict(apbcy=True, stripe=stripe, stripe_dir="x")
    th0, b0 = make_builder(Lx, Ly, Nu, Nd, U, n, tau, tp, tpp, True, 0.0, **kw)
    th = {k: jnp.asarray(np.asarray(v) + 0.05 * rng.standard_normal(np.shape(v))) for k, v in th0.items()}
    p0 = b0(th)
    for ddir in ("x", "y"):
        h0, dh0, d2h0 = hop_derivs(Lx, Ly, tp, tpp, ddir=ddir, **bc)
        dp = b0.dA(th, ddir)
        d = 1e-5
        bp = make_builder(Lx, Ly, Nu, Nd, U, n, tau, tp, tpp, True, d, twist_dir=ddir, **kw)[1]
        bm = make_builder(Lx, Ly, Nu, Nd, U, n, tau, tp, tpp, True, -d, twist_dir=ddir, **kw)[1]
        pp, pm = bp(th), bm(th)
        dT_fd = (get_T(pp) - get_T(pm)) / (2 * d)
        eT = float(jnp.max(jnp.abs(dT_fd - dp["T"])))
        eP = 0.0
        for k, s in (("phi_up", 0), ("phi_dn", 1)):
            P = lambda q: get_phis(q)[s] @ get_phis(q)[s].conj().T
            dP_fd = (P(pp) - P(pm)) / (2 * d)
            ph0 = get_phis(p0)[s]; dph = dp[k]
            dP = dph @ ph0.conj().T + ph0 @ dph.conj().T
            eP = max(eP, float(jnp.max(jnp.abs(dP_fd - dP))))
        # per-sample X
        rl = jax.jit(make_rho_local(dh0, d2h0))
        tw = lambda A: ({"A": A} if ddir == "x" else {"Ay": A, "ddir": "y"})
        fp = make_funcs(hopping(Lx, Ly, tp, tpp, **bc, **tw(d)), U, 0.0, hopping(Lx, Ly, tp, tpp, deriv=True, **bc, **tw(d)))[0]
        fm = make_funcs(hopping(Lx, Ly, tp, tpp, **bc, **tw(-d)), U, 0.0, hopping(Lx, Ly, tp, tpp, deriv=True, **bc, **tw(-d)))[0]
        eX = 0.0; Xs = []
        for c in range(4):
            xx = jnp.asarray(np.where(rng.random((2, n, Lx * Ly)) < 0.5, 1.0, -1.0))
            X, J0, dl = rl(p0, dp, xx)
            Jp, sp, lp = fp.jloc(pp, xx); Jm, sm, lm = fm.jloc(pm, xx)
            dl_fd = ((lp - lm) + jnp.log((sp + 0j) / (sm + 0j))) / (2 * d); dJ_fd = (Jp - Jm) / (2 * d)   # ratio: no branch cut
            X_fd = dl_fd * (Jp + Jm) / 2 + dJ_fd
            eX = max(eX, float(abs(X - X_fd) / (abs(X) + 1e-12))); Xs.append(complex(X))
        print(f"stripe={stripe} {ddir}: |dT-fd| {eT:.1e}  |dP-fd| {eP:.1e}  rel|X-fd| {eX:.1e}  X samples {[f'{x.real:.4f}{x.imag:+.1e}j' for x in Xs]}",
              flush=True)
