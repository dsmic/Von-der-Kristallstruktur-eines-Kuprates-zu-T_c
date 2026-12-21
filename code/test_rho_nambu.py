"""Check of vafqmc_nambu.make_rho_local_n (uniform twist, m = 0) against central finite differences of the twisted Nambu builder
(nambu_builder(A = +-d): K(A) in the propagator and in the BCS-state Hamiltonian, pairing block untwisted), unprojected and
number-projected, attractive (s-wave) and repulsive (d-wave), float64."""
import sys, numpy as np, jax, jax.numpy as jnp
jax.config.update("jax_enable_x64", True)
sys.path.insert(0, ".")
import vafqmc_nambu as vn
from vafqmc import hopping
from vafqmc_rho import hop_derivs

def J_and_l(p, xx, h, dh, proj):
    R, lr, sr = vn.propagate(p, xx[1]); Lm, ll, sl = vn.propagate(p, xx[0]); Lh = Lm.conj().T; Ns = h.shape[0]
    jl = lambda M: jnp.sum(dh * M[:Ns, :Ns].T) + jnp.trace(dh) - jnp.sum(dh * M[Ns:, Ns:])
    if proj is None:
        O = Lh @ R; ph, ld = jnp.linalg.slogdet(O); return complex(ld + jnp.log(ph) + lr + ll + sr + sl), complex(jl(R @ jnp.linalg.solve(O, Lh)))
    N0, Nq = proj; ws, Js = [], []
    for phi in np.pi * np.arange(Nq) / Nq:
        dq = np.concatenate([np.full(Ns, np.exp(1j * phi)), np.full(Ns, np.exp(-1j * phi))]); Rq = dq[:, None] * R; O = Lh @ Rq
        ph, ld = jnp.linalg.slogdet(O); ws.append(complex(ld + jnp.log(ph) + 1j * phi * (Ns - N0))); Js.append(complex(jl(Rq @ jnp.linalg.solve(O, Lh))))
    ws = np.array(ws); mx = ws.real.max(); w = np.exp(ws - mx)
    return np.log(w.sum()) + mx + complex(lr + ll + sr + sl), complex((w * np.array(Js)).sum() / w.sum())

rng = np.random.default_rng(5)
for (Lx, Ly, U, tp, tpp, N0) in ((4, 2, -4.0, 0.0, 0.0, 4), (4, 2, 4.0, -0.2, 0.0, 6), (6, 2, -6.0, -0.2, 0.1, 8)):
    Ns = Lx * Ly; n = 2; d = 1e-5
    th0, b0 = vn.nambu_builder(Lx, Ly, Ns, U, n, 0.6, tp, tpp, False, 0.0, mu0=-0.3 if U < 0 else 0.2, d0=0.3, af0=0.1)
    th = {k: jnp.asarray(np.asarray(v) + 0.05 * rng.standard_normal(np.shape(v))) for k, v in th0.items()}
    th["alpha"] = th["alpha"].at[5].set(0.2)
    p0 = b0(th); dp = b0.dA(th, "x", 0)
    bp = vn.nambu_builder(Lx, Ly, Ns, U, n, 0.6, tp, tpp, False, d, mu0=0.0)[1]; bm = vn.nambu_builder(Lx, Ly, Ns, U, n, 0.6, tp, tpp, False, -d, mu0=0.0)[1]
    pp, pm = bp(th), bm(th)
    h0, dh0, d2h0 = hop_derivs(Lx, Ly, tp, tpp, ddir="x")
    hp_ = hopping(Lx, Ly, tp, tpp, A=d); hm_ = hopping(Lx, Ly, tp, tpp, A=-d)
    dhp = hopping(Lx, Ly, tp, tpp, A=d, deriv=True); dhm = hopping(Lx, Ly, tp, tpp, A=-d, deriv=True)
    for proj in (None, (N0, Ns + 1)):
        rl = jax.jit(vn.make_rho_local_n(dh0, d2h0, proj))
        errs = []
        for c in range(3):
            xx = jnp.asarray(np.where(rng.random((2, n, Ns)) < 0.5, 1.0, -1.0))
            X, J0, dl = rl(p0, dp, xx)
            lp, Jp = J_and_l(pp, xx, hp_, dhp, proj); lm, Jm = J_and_l(pm, xx, hm_, dhm, proj)
            dl_fd = (lp - lm) / (2 * d); dl_fd = complex(dl_fd.real, (((lp - lm).imag + np.pi) % (2 * np.pi) - np.pi) / (2 * d))
            X_fd = dl_fd * (Jp + Jm) / 2 + (Jp - Jm) / (2 * d)
            errs.append(abs(complex(X) - X_fd) / (abs(X_fd) + 1e-12))
        print(f"{Lx}x{Ly} U={U} t'={tp} t''={tpp} proj={proj}: rel|X - FD| {max(errs):.1e}  (X {complex(X).real:+.4f}{complex(X).imag:+.1e}j)", flush=True)
