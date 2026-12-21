"""Exact Fock check of the Nambu d-wave pair estimator (vafqmc_nambu.pd_from_M, eloc.pair) incl. pairing and projection:
P_d(r) = (1/N) sum_i <D+_i D_{i+r}>, D+_i = 1/2 sum_a W[a,i] b+_{i,J[a,i]}, b+_ij = (c+_iu c+_jd - c+_id c+_ju)/sqrt2."""
import sys, numpy as np, scipy.sparse as sp, jax, jax.numpy as jnp
from scipy.sparse.linalg import expm_multiply
jax.config.update("jax_enable_x64", True)
sys.path.insert(0, ".")
import vafqmc_nambu as vn
from vafqmc import hopping, pair_spec
from test_nambu_exact import fock_ops
rng = np.random.default_rng(11)
for (Lx, Ly, U, tp) in ((4, 2, 4.0, -0.2), (4, 2, -4.0, 0.0)):
    N = Lx * Ly; n = 2; h = hopping(Lx, Ly, tp, 0.0)
    th0, b = vn.nambu_builder(Lx, Ly, N, U, n, 0.6, tp, 0.0, False, 0.0, mu0=0.1, d0=0.3, af0=0.1, pairing="d")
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
    disps = [(2, 0), (1, 1), (0, 0)]
    I, J, W, Mi = map(np.asarray, pair_spec(Lx, Ly, disps))
    bdag = lambda i, j: (dag(c[i]) @ dag(c[N + j]) - dag(c[N + i]) @ dag(c[j])) / np.sqrt(2)
    Ddag = [0.5 * sum(W[aa, i] * bdag(i, J[aa, i]) for aa in range(4)) for i in range(N)]
    Pops = [sum(Ddag[i] @ dag(Ddag[Mi[r, i]]) for i in range(N)) / N for r in range(len(disps))]
    Nmb = sum(nup) + sum(ndn); N0 = 2 * int(round(np.real(N / 2 + 0.0) / 1)) if U < 0 else N
    _, _, _, _, egc = vn.make_funcs(h, U, 0.0, None); ep = vn.make_proj(h, U, N0, N + 1)
    Pv = (np.abs(np.real(Nmb.diagonal()) - N0) < 0.5).astype(float); spec = pair_spec(Lx, Ly, disps)
    e1, e2 = [], []
    for _ in range(3):
        xx = np.where(rng.random((2, n, N)) < 0.5, 1.0, -1.0); vR, vL = prop(xx[1]), prop(xx[0])
        ex = np.array([np.vdot(vL, P_ @ vR) / np.vdot(vL, vR) for P_ in Pops]); exp_ = np.array([np.vdot(vL, P_ @ (Pv * vR)) / np.vdot(vL, Pv * vR) for P_ in Pops])
        e1.append(np.max(np.abs(np.asarray(egc.pair(p, jnp.asarray(xx), spec)[0]) - ex))); e2.append(np.max(np.abs(np.asarray(ep.pair(p, jnp.asarray(xx), spec)[0]) - exp_)))
    print(f"{Lx}x{Ly} U={U}: max|dP_d| unprojected {max(e1):.1e}, projected (N0={N0}) {max(e2):.1e}   (P_d ex {np.round(ex.real, 5)})", flush=True)
