"""Exact Fock-space check of the Nambu (BCS) VAFQMC estimators WITH pairing (Delta != 0), float64.
Physical Fock space of a small cluster (Jordan-Wigner, modes: up i -> i, down i -> N+i). Nambu field psi_a = c_{a up} (a < N),
psi_{N+i} = c^dagger_{i down} (d_i = c^dagger_{i dn}); the Nambu "vacuum" is |all down sites filled>.
BCS state |Psi0> = prod_k gamma_k^dagger |vac_d>, gamma_k^dagger = sum_a phi[a,k] psi_a^dagger.
Propagation exactly as vafqmc_nambu.propagate: Psi(x) = E_n D_n ... E_1 D_1 E_0 Psi0, E_l = exp(-psi^dag T_l psi),
D_l = exp(sum_i a_li x_li (n_i up - n_i dn)) (physical Ising HS; the code writes it as (n_up + n_d) times the scalar exp(-a x)).
Checked: E_L = <Psi(x')|H - mu N|Psi(x)> / <Psi(x')|Psi(x)> and N_L against eloc_gc / nloc, and log-weight differences
between configurations against log|w| (+ phase)."""
import sys, numpy as np, scipy.sparse as sp, jax, jax.numpy as jnp
from scipy.sparse.linalg import expm_multiply
jax.config.update("jax_enable_x64", True)
sys.path.insert(0, ".")
import vafqmc_nambu as vn
from vafqmc import hopping

def fock_ops(M):
    """annihilators c_m (sparse, 2^M) with Jordan-Wigner sign"""
    dim = 2 ** M; ops = []
    for m in range(M):
        rows, cols, vals = [], [], []
        for s in range(dim):
            if s >> m & 1:
                sign = (-1) ** bin(s & ((1 << m) - 1)).count("1")
                rows.append(s ^ (1 << m)); cols.append(s); vals.append(sign)
        ops.append(sp.csr_matrix((vals, (rows, cols)), shape=(dim, dim), dtype=complex))
    return ops

def run(Lx, Ly, U, mu, n, seed):
    N = Lx * Ly; rng = np.random.default_rng(seed)
    h = hopping(Lx, Ly, -0.2, 0.1)
    th0, b = vn.nambu_builder(Lx, Ly, N, U, n, 0.6, -0.2, 0.1, False, 0.0, mu0=0.2, d0=0.3, af0=0.2)
    th = {k: jnp.asarray(np.asarray(v) + 0.1 * rng.standard_normal(np.shape(v))) for k, v in th0.items()}
    th["alpha"] = th["alpha"].at[5].set(0.25)          # propagator d-wave field
    p = b(th)
    T = 0.5 * (p["T"] + np.swapaxes(p["T"], -1, -2)) + 0.5j * (p["Ti"] - np.swapaxes(p["Ti"], -1, -2))
    T = np.asarray(T); a = np.asarray(p["a"]); phi = np.asarray(p["phi"] + 1j * p["phi_i"])
    c = fock_ops(2 * N); dag = lambda o: o.conj().T
    psi = [c[i] for i in range(N)] + [dag(c[N + i]) for i in range(N)]          # psi_a
    nup = [dag(c[i]) @ c[i] for i in range(N)]; ndn = [dag(c[N + i]) @ c[N + i] for i in range(N)]
    Hk = sum(h[i, j] * (dag(c[i]) @ c[j] + dag(c[N + i]) @ c[N + j]) for i in range(N) for j in range(N) if h[i, j] != 0)
    Hmb = Hk + U * sum(nup[i] @ ndn[i] for i in range(N)); Nmb = sum(nup) + sum(ndn)
    def T_mb(Tl):
        return sum(Tl[x, y] * (dag(psi[x]) @ psi[y]) for x in range(2 * N) for y in range(2 * N) if abs(Tl[x, y]) > 1e-14)
    Tmb = [T_mb(T[l]) for l in range(n + 1)]
    vac = np.zeros(2 ** (2 * N), complex); vac[sum(1 << (N + i) for i in range(N))] = 1.0
    st = vac
    for k in range(N):
        st = sum(phi[x, k] * (dag(psi[x]) @ st) for x in range(2 * N))
    def prop(x):
        v = expm_multiply(-Tmb[0], st)
        for l in range(n):
            # physical Ising HS: repulsive exp(lam s (n_up - n_dn)), attractive exp(lam s (n_up + n_dn - 1))
            if U > 0: D = sum(a[l, i] * x[l, i] * (nup[i] - ndn[i]) for i in range(N))
            else: D = sum(a[l, i] * x[l, i] * (nup[i] + ndn[i] - sp.identity(2 ** (2 * N))) for i in range(N))
            v = np.exp(D.diagonal()) * v                                  # D diagonal in the occupation basis
            v = expm_multiply(-Tmb[l + 1], v)
        return v
    _, nloc, _, _, eloc_gc = vn.make_funcs(h, U, mu, None)
    res = []
    xs = [np.where(rng.random((2, n, N)) < 0.5, 1.0, -1.0) for _ in range(3)]
    lw_code, lw_ex = [], []
    for xx in xs:
        vR, vL = prop(xx[1]), prop(xx[0])
        ov = np.vdot(vL, vR)
        E_ex = np.vdot(vL, (Hmb - mu * Nmb) @ vR) / ov; N_ex = np.vdot(vL, Nmb @ vR) / ov
        e_c, ph, lw = eloc_gc(p, jnp.asarray(xx)); n_c = nloc(p, jnp.asarray(xx))[0]
        res.append((abs(complex(e_c) - E_ex), abs(complex(n_c) - N_ex), complex(E_ex), complex(N_ex)))
        lw_code.append(complex(np.log(complex(ph))) + float(lw)); lw_ex.append(np.log(ov))
    # number projection: exact projector onto N0 (diagonal in the occupation basis) vs make_proj
    Ndiag = np.real(Nmb.diagonal())
    N0e = 2 * int(round(np.real(res[0][3]) / 2))
    for N0 in (N0e, N0e + 2):
        for Nq in (N + 1, 3, 2):
            ep = vn.make_proj(h, U, N0, Nq); Pv = (np.abs(Ndiag - N0) < 0.5).astype(float)
            dE, dlw = [], []; lwc0 = lwe0 = None
            for xx in xs:
                vR, vL = prop(xx[1]), prop(xx[0]); vRp = Pv * vR
                ovp = np.vdot(vL, vRp); E_ex = np.vdot(vL, Hmb @ vRp) / ovp
                e_c, ph, lw = ep(p, jnp.asarray(xx))
                dE.append(abs(complex(e_c) - E_ex))
                lc = complex(np.log(complex(ph))) + float(lw); le = np.log(ovp)
                if lwc0 is None: lwc0, lwe0 = lc, le
                else:
                    d = (lc - lwc0) - (le - lwe0); dlw.append(abs(complex(d.real, (d.imag + np.pi) % (2 * np.pi) - np.pi)))
            print(f"   projection N0={N0} Nq={Nq}: max|dE_proj| {max(dE):.1e}  log-weight diffs {[f'{d:.1e}' for d in dlw]}  (E_proj ex {E_ex.real:.4f})", flush=True)
    # s-wave pair correlations: Delta_i = c_idn c_iup (physical), O = sum_ij (Delta+_i Delta_j + Delta_i Delta+_j) / (4 N^2)
    Dl = [c[N + i] @ c[i] for i in range(N)]
    Opair = sum(dag(Dl[i]) @ Dl[j] + Dl[i] @ dag(Dl[j]) for i in range(N) for j in range(N)) / (4 * N * N)
    dP, dPp = [], []
    N0e2 = 2 * int(round(np.real(res[0][3]) / 2)); Pv2 = (np.abs(np.real(Nmb.diagonal()) - N0e2) < 0.5).astype(float)
    epp = vn.make_proj(h, U, N0e2, N + 1)
    for xx in xs:
        vR, vL = prop(xx[1]), prop(xx[0])
        ex = np.vdot(vL, Opair @ vR) / np.vdot(vL, vR)
        dsq = complex(eloc_gc.pairs(p, jnp.asarray(xx))[0]); dP.append(abs(dsq - ex))
        vRp = Pv2 * vR; exp_ = np.vdot(vL, Opair @ vRp) / np.vdot(vL, vRp)
        dsqp = complex(epp.pairs(p, jnp.asarray(xx))[0]); dPp.append(abs(dsqp - exp_))
    print(f"   pairs: max|d<Delta^2>| unprojected {max(dP):.1e}, projected N0={N0e2} {max(dPp):.1e}  (ex {ex.real:.5f} / {exp_.real:.5f})", flush=True)
    dl = [(lw_code[k] - lw_code[0]) - (lw_ex[k] - lw_ex[0]) for k in range(1, 3)]
    dl = [complex(d.real, (d.imag + np.pi) % (2 * np.pi) - np.pi) for d in dl]
    print(f"{Lx}x{Ly} U={U} mu={mu} n={n}: max|dE| {max(r[0] for r in res):.1e}  max|dN| {max(r[1] for r in res):.1e}  "
          f"log-weight diffs {[f'{abs(d):.1e}' for d in dl]}  (E_L ex {[f'{r[2].real:.4f}{r[2].imag:+.4f}j' for r in res]}, N {[f'{r[3].real:.3f}' for r in res]})", flush=True)

run(2, 2, 4.0, 0.5, 2, 1)
run(3, 2, 6.0, 0.3, 2, 2)
run(2, 2, -4.0, -0.5, 2, 3)
run(3, 2, -6.0, -0.3, 2, 4)
