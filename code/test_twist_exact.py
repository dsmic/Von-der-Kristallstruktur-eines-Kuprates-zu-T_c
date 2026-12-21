"""Exact Fock-space check of the twisted Nambu estimators (uniform-gauge twist + pair winding, complex h, T, phi, W):
E_L (unprojected eloc and projected make_proj) and P_d (pair, projected pair) against <Psi(x')|O|Psi(x)>/<Psi(x')|Psi(x)>."""
import sys, os, numpy as np, scipy.sparse as sp, jax, jax.numpy as jnp
from scipy.sparse.linalg import expm_multiply
jax.config.update("jax_enable_x64", True)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import vafqmc_nambu as vn
from vafqmc import hopping, pair_spec
sys.path.insert(1, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "code"))
from test_nambu_exact import fock_ops
rng = np.random.default_rng(5)
for (Lx, Ly, U, tp, sx, sy) in ((4, 2, 4.0, -0.2, 0.3, -0.2), (4, 2, -4.0, 0.0, -0.45, 0.35), (2, 3, 4.0, 0.1, 0.12, 0.31)):
    N = Lx * Ly; n = 2; Ax, Ay = 2 * np.pi * sx / Lx, 2 * np.pi * sy / Ly; wind = (int(np.round(2 * sx)), int(np.round(2 * sy)))
    h = hopping(Lx, Ly, tp, 0.0, A=Ax, Ay=Ay)
    th0, b = vn.nambu_builder(Lx, Ly, N, U, n, 0.6, tp, 0.0, False, Ax, mu0=0.1, d0=0.3, af0=0.1, pairing="d", Ay=Ay, wind=wind)
    th = {k: jnp.asarray(np.asarray(v) + 0.05 * rng.standard_normal(np.shape(v))) for k, v in th0.items()}; th["alpha"] = th["alpha"].at[5].set(0.2)
    p = b(th); T = np.asarray(0.5 * (p["T"] + np.swapaxes(p["T"], -1, -2)) + 0.5j * (p["Ti"] - np.swapaxes(p["Ti"], -1, -2)))
    a = np.asarray(p["a"]); phi = np.asarray(p["phi"] + 1j * p["phi_i"])
    c = fock_ops(2 * N); dag = lambda o: o.conj().T
    psi = [c[i] for i in range(N)] + [dag(c[N + i]) for i in range(N)]
    nup = [dag(c[i]) @ c[i] for i in range(N)]; ndn = [dag(c[N + i]) @ c[N + i] for i in range(N)]
    Tmb = [sum(T[l][x, y] * (dag(psi[x]) @ psi[y]) for x in range(2 * N) for y in range(2 * N) if abs(T[l][x, y]) > 1e-14) for l in range(n + 1)]
    vac = np.zeros(2 ** (2 * N), complex); vac[sum(1 << (N + i) for i in range(N))] = 1.0; st = vac
    for k in range(N): st = sum(phi[x, k] * (dag(psi[x]) @ st) for x in range(2 * N))
    Id = sp.identity(2 ** (2 * N))
    def prop(x):
        v = expm_multiply(-Tmb[0], st)
        for l in range(n):
            D = sum(a[l, i] * x[l, i] * ((nup[i] - ndn[i]) if U > 0 else (nup[i] + ndn[i] - Id)) for i in range(N))
            v = expm_multiply(-Tmb[l + 1], np.exp(D.diagonal()) * v)
        return v
    Hmb = sum(h[i, j] * (dag(c[i]) @ c[j] + dag(c[N + i]) @ c[N + j]) for i in range(N) for j in range(N) if abs(h[i, j]) > 1e-14) + U * sum(nup[i] @ ndn[i] for i in range(N))
    disps = [(2, 0), (1, 1), (0, 0), (1, 0)]
    spec = pair_spec(Lx, Ly, disps, False, False, wind); I, J, W, Mi = map(np.asarray, spec)
    bdag = lambda i, j: (dag(c[i]) @ dag(c[N + j]) - dag(c[N + i]) @ dag(c[j])) / np.sqrt(2)
    Ddag = [0.5 * sum(W[aa, i] * bdag(i, J[aa, i]) for aa in range(4)) for i in range(N)]
    Pops = [sum(Ddag[i] @ dag(Ddag[Mi[r, i]]) for i in range(N)) / N for r in range(len(disps))]
    Nmb = sum(nup) + sum(ndn); N0 = N if U > 0 else 2 * (N // 4)
    eloc, _, _, _, egc = vn.make_funcs(jnp.asarray(h), U, 0.0, None); ep = vn.make_proj(jnp.asarray(h), U, N0, N + 1)
    Pv = (np.abs(np.real(Nmb.diagonal()) - N0) < 0.5).astype(float)
    eE, eEp, e1, e2 = [], [], [], []
    for _ in range(3):
        xx = np.where(rng.random((2, n, N)) < 0.5, 1.0, -1.0); vR, vL = prop(xx[1]), prop(xx[0])
        EL = np.vdot(vL, Hmb @ vR) / np.vdot(vL, vR); ELp = np.vdot(vL, Hmb @ (Pv * vR)) / np.vdot(vL, Pv * vR)
        ex = np.array([np.vdot(vL, P_ @ vR) / np.vdot(vL, vR) for P_ in Pops]); exp_ = np.array([np.vdot(vL, P_ @ (Pv * vR)) / np.vdot(vL, Pv * vR) for P_ in Pops])
        eE.append(abs(complex(eloc(p, jnp.asarray(xx))[0]) - EL)); eEp.append(abs(complex(ep(p, jnp.asarray(xx))[0]) - ELp))
        e1.append(np.max(np.abs(np.asarray(egc.pair(p, jnp.asarray(xx), spec)[0]) - ex))); e2.append(np.max(np.abs(np.asarray(ep.pair(p, jnp.asarray(xx), spec)[0]) - exp_)))
    print(f"{Lx}x{Ly} U={U} tw ({sx},{sy}) wind {wind}: |dE_L| {max(eE):.1e}, projected {max(eEp):.1e} | |dP_d| {max(e1):.1e}, projected {max(e2):.1e}"
          f"  (E_L {EL.real:.4f}{EL.imag:+.4f}i, P_d {np.round(ex, 4)})", flush=True)
