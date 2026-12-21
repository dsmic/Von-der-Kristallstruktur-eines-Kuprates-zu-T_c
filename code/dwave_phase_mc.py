"""Phase-only d-wave Monte Carlo (static path, classical pair phases + exact BdG fermions) -> rho_s(T), T_KT, c_d.

Effective model (units t_eff = 1; t_eff = f * t with f = rho_NQS / rho_0 so that rho_s(0) matches the NQS stiffness):
  H = sum_ij h_ij c+_i c_j (spin-summed; -t nn, -t' diagonal, -t'' (2,0)/(0,2), -mu)
    + sum_<ij> D_ij (c+_i^ c+_j_ + c+_j^ c+_i_) + h.c.,
  D_ij = Db * d_ij * exp(i (theta_i + wrap(theta_j - theta_i)/2)),  d_ij = +1 (x bond), -1 (y bond).
  Amplitude frozen at Db (max gap Delta0 = 4 Db); site phases theta_i sampled with weight exp(-beta Omega_f[theta]),
  Omega_f = -T sum_{all 2N BdG eigenvalues} ln(2 cosh(beta E/2)).
Updates: Metropolis, single-site phase moves; Delta Omega from a travelling Lc x Lc cluster (OBC) around the site.
Stiffness (helicity modulus) on the full lattice: electron twist A per bond along x (y),
  rho = [<Omega''> - beta (<Omega'^2> - <Omega'>^2)] / (4N),  same normalisation as the NQS (E = E0 + 2 N rho A^2);
  pair phase twist = 2A, so rho is the XY coupling: KT at rho(T) = 2T/pi, c = T_KT / rho(0) (XY: 0.893).
Usage: python dwave_phase_mc.py L T tag [--Db 0.05] [--mu auto] [--n 0.86] [--tp -0.19] [--tpp 0.18] [--Lc 8]
       [--sweeps 3000] [--therm 500] [--every 20] [--seed 1] [--test]"""
import argparse, json, sys, time
import numpy as np

p = argparse.ArgumentParser()
p.add_argument("L", type=int); p.add_argument("T", type=float); p.add_argument("tag")
p.add_argument("--Db", type=float, default=0.05); p.add_argument("--n", type=float, default=0.86)
p.add_argument("--mu", type=float, default=None); p.add_argument("--tp", type=float, default=-0.19)
p.add_argument("--tpp", type=float, default=0.18); p.add_argument("--Lc", type=int, default=8)
p.add_argument("--sweeps", type=int, default=3000); p.add_argument("--therm", type=int, default=500)
p.add_argument("--every", type=int, default=20); p.add_argument("--seed", type=int, default=1)
p.add_argument("--dA", type=float, default=2e-3); p.add_argument("--test", action="store_true")
p.add_argument("--start", default="ordered", help="ordered | random")
a = p.parse_args()
L, T, Db, Lc = a.L, a.T, a.Db, a.Lc
N = L * L; beta = 1.0 / T
rng = np.random.default_rng(a.seed)
HOPS = [((1, 0), 1.0), ((0, 1), 1.0), ((1, 1), a.tp), ((1, -1), a.tp), ((2, 0), a.tpp), ((0, 2), a.tpp)]


def eps_k(kx, ky):
    return -2 * (np.cos(kx) + np.cos(ky)) - 4 * a.tp * np.cos(kx) * np.cos(ky) - 2 * a.tpp * (np.cos(2 * kx) + np.cos(2 * ky))


def kspace(mu, Lk=512):
    """uniform BdG on an Lk x Lk k grid at T=0: density, stiffness rho(0) and rho_QP(T) (no phase fluctuations)."""
    k = 2 * np.pi * np.arange(Lk) / Lk; KX, KY = np.meshgrid(k, k, indexing="ij")
    xi = eps_k(KX, KY) - mu; dk = 2 * Db * (np.cos(KX) - np.cos(KY)); E = np.sqrt(xi ** 2 + dk ** 2)
    n = 1 - np.mean(xi / E)
    return n, KX, KY, xi, dk, E


def mu_for_n(n):
    lo, hi = -4.0, 4.0
    for _ in range(60):
        m = 0.5 * (lo + hi)
        if kspace(m, 256)[0] < n: lo = m
        else: hi = m
    return 0.5 * (lo + hi)


mu = a.mu if a.mu is not None else mu_for_n(a.n)


def rho_uniform(T_, Lk=512):
    """mean-field stiffness of the uniform d-wave state (twist A on electrons, x): rho = (1/4N) d2 Omega/dA2, k-space.
    Omega(A) = sum_k [xi_k^- ... ] evaluated by finite differences of the BdG free energy with xi_up(k+A), xi_dn(-k+A)."""
    k = 2 * np.pi * np.arange(Lk) / Lk; KX, KY = np.meshgrid(k, k, indexing="ij"); dk = 2 * Db * (np.cos(KX) - np.cos(KY))

    def Om(A):
        x1 = eps_k(KX + A, KY) - mu; x2 = eps_k(-KX + A, -KY) - mu   # up electron k+A, down electron -k+A
        s = 0.5 * (x1 + x2); d = 0.5 * (x1 - x2); E = np.sqrt(s ** 2 + dk ** 2)
        Ep, Em = d + E, d - E   # BdG eigenvalues
        f = (lambda e: -T_ * np.logaddexp(0, -e / T_)) if T_ > 0 else (lambda e: np.minimum(e, 0))
        return np.sum(f(Ep) + f(Em) + x2)   # + x2: constant from anticommuting c_dn (A-dependent!)
    h = 1e-3
    return (Om(h) - 2 * Om(0) + Om(-h)) / h ** 2 / (4 * Lk * Lk)


# ---------- real space ----------
def site(x, y, Ls):
    return (x % Ls) + Ls * (y % Ls)


def hop_matrix(Ls, A=(0.0, 0.0), pbc=True):
    """N x N hopping (spin up block), -t e^{i A.d} c+_{r+d} c_r + h.c., minus mu."""
    M = np.zeros((Ls * Ls, Ls * Ls), complex)
    for x in range(Ls):
        for y in range(Ls):
            i = site(x, y, Ls)
            for (dx, dy), t in HOPS:
                if t == 0: continue
                if not pbc and not (0 <= x + dx < Ls and 0 <= y + dy < Ls): continue
                j = site(x + dx, y + dy, Ls); ph = np.exp(1j * (A[0] * dx + A[1] * dy))
                M[j, i] += -t * ph; M[i, j] += -t * np.conj(ph)
    M -= mu * np.eye(Ls * Ls)
    return M


def nn_bonds(Ls, pbc=True):
    """list of (i, j, d) nearest-neighbour bonds, d = +1 x, -1 y"""
    B = []
    for x in range(Ls):
        for y in range(Ls):
            if pbc or x + 1 < Ls: B.append((site(x, y, Ls), site(x + 1, y, Ls), 1.0))
            if pbc or y + 1 < Ls: B.append((site(x, y, Ls), site(x, y + 1, Ls), -1.0))
    return np.array([b[0] for b in B]), np.array([b[1] for b in B]), np.array([b[2] for b in B])


def pair_amp(thi, thj, d):
    w = np.angle(np.exp(1j * (thj - thi)))
    return Db * d * np.exp(1j * (thi + 0.5 * w))


def omega(evals):
    return -T * np.sum(np.logaddexp(0.5 * beta * evals, -0.5 * beta * evals))   # -T sum ln(2cosh(bE/2))


def bdg(h, bi, bj, bd, th, n):
    D = np.zeros((n, n), complex); v = pair_amp(th[bi], th[bj], bd)
    np.add.at(D, (bi, bj), v); np.add.at(D, (bj, bi), v)
    return np.block([[h, D], [D.conj().T, -h.T]])


# full lattice
hA = {s: hop_matrix(L, (s * a.dA, 0.0)) for s in (-1, 0, 1)}
hAy = {s: hop_matrix(L, (0.0, s * a.dA)) for s in (-1, 1)}
BI, BJ, BD = nn_bonds(L)


def omega_full(th, h):
    return omega(np.linalg.eigvalsh(bdg(h, BI, BJ, BD, th, N)))


def stiffness_terms(th):
    o0 = omega_full(th, hA[0])
    out = []
    for hp, hm in ((hA[1], hA[-1]), (hAy[1], hAy[-1])):
        op, om = omega_full(th, hp), omega_full(th, hm)
        out.append(((op - om) / (2 * a.dA), (op - 2 * o0 + om) / a.dA ** 2))
    return o0, out   # [(Omega'_x, Omega''_x), (Omega'_y, Omega''_y)]


# travelling cluster (OBC), centred on the updated site
hc = hop_matrix(Lc, pbc=False); ci, cj, cd = nn_bonds(Lc, pbc=False)
cx0 = Lc // 2 - 1
off = np.array([(x - cx0, y - cx0) for y in range(Lc) for x in range(Lc)])   # local index = x + Lc*y


def cluster_sites(i):
    x, y = i % L, i // L
    return ((x + off[:, 0]) % L) + L * ((y + off[:, 1]) % L)


def omega_cluster(th, g):
    return omega(np.linalg.eigvalsh(bdg(hc, ci, cj, cd, th[g], Lc * Lc)))


th = np.zeros(N) if a.start == "ordered" else rng.uniform(0, 2 * np.pi, N)

if a.test:   # compare cluster Delta Omega with full-lattice Delta Omega for random single-site moves
    th = rng.normal(0, 0.6, N)
    for _ in range(6):
        i = rng.integers(N); new = th.copy(); new[i] += rng.uniform(-1.5, 1.5); g = cluster_sites(i)
        dfull = omega_full(new, hA[0]) - omega_full(th, hA[0]); dcl = omega_cluster(new, g) - omega_cluster(th, g)
        print(f"site {i}: dOmega full {dfull:+.6f}  cluster(Lc={Lc}) {dcl:+.6f}")
    n0, *_ = kspace(mu); print(f"mu={mu:.4f} n(k-space)={n0:.4f}  rho_uniform(T=0)={rho_uniform(0):.4f}  rho_uniform(T)={rho_uniform(T):.4f}")
    sys.exit()

print(f"L={L} T={T} Db={Db} (Delta0={4*Db}) mu={mu:.4f} n={a.n} tp={a.tp} tpp={a.tpp} Lc={Lc}; rho_MF(0)={rho_uniform(0):.4f} rho_MF(T)={rho_uniform(T):.4f}", flush=True)
step = 1.0; acc = tries = 0; meas = []; t0 = time.time()
for sw in range(a.sweeps):
    for i in rng.permutation(N):
        g = cluster_sites(i); o_old = omega_cluster(th, g)
        old = th[i]; th[i] = old + rng.uniform(-step, step); o_new = omega_cluster(th, g)
        tries += 1
        if o_new <= o_old or rng.random() < np.exp(-beta * (o_new - o_old)): acc += 1
        else: th[i] = old
    if sw < a.therm and (sw + 1) % 10 == 0:   # adapt step to ~40 % acceptance
        r = acc / tries; step = min(np.pi, step * (1.25 if r > 0.45 else 0.8 if r < 0.35 else 1.0)); acc = tries = 0
    if sw >= a.therm and (sw + 1) % a.every == 0:
        o0, ((dx, ddx), (dy, ddy)) = stiffness_terms(th)
        m = abs(np.mean(np.exp(1j * th)))
        cb = np.mean(np.cos(th[BJ] - th[BI]))
        meas.append((o0, dx, ddx, dy, ddy, m, cb))
        M = np.array(meas)
        def rho(c1, c2):
            return (np.mean(M[:, c2]) - beta * np.var(M[:, c1])) / (4 * N)
        print(f"sw {sw+1} acc {acc/max(tries,1):.2f} step {step:.2f} |m| {m:.3f} cos {cb:.3f}  rho_x {rho(1,2):.4f} rho_y {rho(3,4):.4f} "
              f"(n={len(M)}, {time.time()-t0:.0f}s)", flush=True)
M = np.array(meas); nb = 5; bl = np.array_split(np.arange(len(M)), nb)
def rho_b(c1, c2, idx):
    return (np.mean(M[idx, c2]) - beta * np.var(M[idx, c1])) / (4 * N)
rx = rho_b(1, 2, np.arange(len(M))); ry = rho_b(3, 4, np.arange(len(M)))
bx = [rho_b(1, 2, b) for b in bl]; by = [rho_b(3, 4, b) for b in bl]
res = dict(L=L, T=T, Db=Db, mu=mu, n=a.n, tp=a.tp, tpp=a.tpp, Lc=Lc, sweeps=a.sweeps, therm=a.therm, nmeas=len(M),
           rho_x=rx, drho_x=float(np.std(bx) / np.sqrt(nb - 1)), rho_y=ry, drho_y=float(np.std(by) / np.sqrt(nb - 1)),
           rho=(rx + ry) / 2, drho=float(np.std([(u + v) / 2 for u, v in zip(bx, by)]) / np.sqrt(nb - 1)),
           m=float(np.mean(M[:, 5])), cosb=float(np.mean(M[:, 6])), rho_MF0=rho_uniform(0), rho_MFT=rho_uniform(T), time=time.time() - t0)
print(json.dumps(res)); json.dump(res, open(a.tag + ".json", "w"))
