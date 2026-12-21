"""Block-phase d-wave Monte Carlo: classical pair phases on a coarse b x b block lattice (scale ~ xi0), exact BdG fermions.

Same fermion model and units as dwave_phase_mc.py (t_eff = 1, t'/t, t''/t, n = 0.86, Delta0 = 4 Db).
Order field: block phases Theta_B on an (L/b) x (L/b) torus, block centres at ((Bx+1/2) b - 1/2, ...).
Site field psi_i = bilinear interpolation of exp(i Theta_B) (periodic) -> |psi| < 1 where neighbouring blocks disagree
(vortex cores get suppressed amplitude automatically). Bond field Delta_ij = Db d_ij (psi_i + psi_j)/2, d = +1 x, -1 y.
Weight exp(-beta Omega_f), Omega_f = -T sum ln(2 cosh(beta E/2)) over the 2N BdG eigenvalues (no |Delta|^2/V term:
amplitude scale fixed, as for a stable pseudogap). Metropolis on single block phases; Delta Omega from a travelling
Lc x Lc OBC cluster centred on the block. Helicity modulus on the full lattice by electron twist (finite differences):
  rho = [<Omega''> - beta var(Omega')]/(4N), KT at rho = 2T/pi, c_d = T_KT/rho(0).
Usage: python dwave_block_mc.py L b T tag [--Db 0.05] [--Lc 12] [--sweeps 2000] [--therm 300] [--every 10] [--test]"""
import argparse, json, sys, time
import numpy as np

p = argparse.ArgumentParser()
p.add_argument("L", type=int); p.add_argument("b", type=int); p.add_argument("T", type=float); p.add_argument("tag")
p.add_argument("--Db", type=float, default=0.05); p.add_argument("--n", type=float, default=0.86)
p.add_argument("--tp", type=float, default=-0.19); p.add_argument("--tpp", type=float, default=0.18)
p.add_argument("--Lc", type=int, default=12); p.add_argument("--sweeps", type=int, default=2000)
p.add_argument("--therm", type=int, default=300); p.add_argument("--every", type=int, default=10)
p.add_argument("--seed", type=int, default=1); p.add_argument("--dA", type=float, default=2e-3)
p.add_argument("--start", default="ordered"); p.add_argument("--test", action="store_true")
a = p.parse_args()
L, b, T, Db, Lc = a.L, a.b, a.T, a.Db, a.Lc
assert L % b == 0
Lb = L // b; NB = Lb * Lb; N = L * L; beta = 1.0 / T
rng = np.random.default_rng(a.seed)
HOPS = [((1, 0), 1.0), ((0, 1), 1.0), ((1, 1), a.tp), ((1, -1), a.tp), ((2, 0), a.tpp), ((0, 2), a.tpp)]


def eps_k(kx, ky):
    return -2 * (np.cos(kx) + np.cos(ky)) - 4 * a.tp * np.cos(kx) * np.cos(ky) - 2 * a.tpp * (np.cos(2 * kx) + np.cos(2 * ky))


def dens(mu, Lk=256):
    k = 2 * np.pi * np.arange(Lk) / Lk; KX, KY = np.meshgrid(k, k, indexing="ij")
    xi = eps_k(KX, KY) - mu; dk = 2 * Db * (np.cos(KX) - np.cos(KY))
    return 1 - np.mean(xi / np.sqrt(xi ** 2 + dk ** 2))


lo, hi = -4.0, 4.0
for _ in range(60):
    m_ = 0.5 * (lo + hi)
    if dens(m_) < a.n: lo = m_
    else: hi = m_
mu = 0.5 * (lo + hi)


def rho_uniform(T_, Lk=512):
    k = 2 * np.pi * np.arange(Lk) / Lk; KX, KY = np.meshgrid(k, k, indexing="ij"); dk = 2 * Db * (np.cos(KX) - np.cos(KY))

    def Om(A):
        x1 = eps_k(KX + A, KY) - mu; x2 = eps_k(-KX + A, -KY) - mu
        s = 0.5 * (x1 + x2); d = 0.5 * (x1 - x2); E = np.sqrt(s ** 2 + dk ** 2)
        f = (lambda e: -T_ * np.logaddexp(0, -e / T_)) if T_ > 0 else (lambda e: np.minimum(e, 0))
        return np.sum(f(d + E) + f(d - E) + x2)
    h = 1e-3
    return (Om(h) - 2 * Om(0) + Om(-h)) / h ** 2 / (4 * Lk * Lk)


def site(x, y, Ls):
    return (x % Ls) + Ls * (y % Ls)


def hop_matrix(Ls, A=(0.0, 0.0), pbc=True):
    M = np.zeros((Ls * Ls, Ls * Ls), complex)
    for x in range(Ls):
        for y in range(Ls):
            i = site(x, y, Ls)
            for (dx, dy), t in HOPS:
                if t == 0: continue
                if not pbc and not (0 <= x + dx < Ls and 0 <= y + dy < Ls): continue
                j = site(x + dx, y + dy, Ls); ph = np.exp(1j * (A[0] * dx + A[1] * dy))
                M[j, i] += -t * ph; M[i, j] += -t * np.conj(ph)
    return M - mu * np.eye(Ls * Ls)


def nn_bonds(Ls, pbc=True):
    B = []
    for x in range(Ls):
        for y in range(Ls):
            if pbc or x + 1 < Ls: B.append((site(x, y, Ls), site(x + 1, y, Ls), 1.0))
            if pbc or y + 1 < Ls: B.append((site(x, y, Ls), site(x, y + 1, Ls), -1.0))
    B = np.array(B)
    return B[:, 0].astype(int), B[:, 1].astype(int), B[:, 2]


# bilinear interpolation weights: site -> 4 blocks (sparse W, N x NB)
W_idx = np.zeros((N, 4), int); W_w = np.zeros((N, 4))
for x in range(L):
    for y in range(L):
        u = (x + 0.5) / b - 0.5; v = (y + 0.5) / b - 0.5
        u0, v0 = int(np.floor(u)), int(np.floor(v)); fu, fv = u - u0, v - v0
        i = site(x, y, L)
        for k_, (du, dv, w) in enumerate(((0, 0, (1 - fu) * (1 - fv)), (1, 0, fu * (1 - fv)), (0, 1, (1 - fu) * fv), (1, 1, fu * fv))):
            W_idx[i, k_] = site(u0 + du, v0 + dv, Lb); W_w[i, k_] = w


def psi_sites(Th, idx=None):
    z = np.exp(1j * Th)
    if idx is None: return np.sum(W_w * z[W_idx], axis=1)
    return np.sum(W_w[idx] * z[W_idx[idx]], axis=1)


def omega(ev):
    return -T * np.sum(np.logaddexp(0.5 * beta * ev, -0.5 * beta * ev))


def bdg(h, bi, bj, bd, psi, n):
    D = np.zeros((n, n), complex); v = Db * bd * 0.5 * (psi[bi] + psi[bj])
    np.add.at(D, (bi, bj), v); np.add.at(D, (bj, bi), v)
    return np.block([[h, D], [D.conj().T, -h.T]])


hA = {s: hop_matrix(L, (s * a.dA, 0.0)) for s in (-1, 0, 1)}
hAy = {s: hop_matrix(L, (0.0, s * a.dA)) for s in (-1, 1)}
BI, BJ, BD = nn_bonds(L)


def omega_full(Th, h):
    return omega(np.linalg.eigvalsh(bdg(h, BI, BJ, BD, psi_sites(Th), N)))


def stiffness_terms(Th):
    o0 = omega_full(Th, hA[0]); out = []
    for hp, hm in ((hA[1], hA[-1]), (hAy[1], hAy[-1])):
        op, om = omega_full(Th, hp), omega_full(Th, hm)
        out.append(((op - om) / (2 * a.dA), (op - 2 * o0 + om) / a.dA ** 2))
    return o0, out


hc = hop_matrix(Lc, pbc=False); ci, cj, cd = nn_bonds(Lc, pbc=False)
off = np.array([(x - Lc // 2, y - Lc // 2) for y in range(Lc) for x in range(Lc)])


def cluster_sites(B):
    bx, by = B % Lb, B // Lb
    cx, cy = int(round((bx + 0.5) * b - 0.5)), int(round((by + 0.5) * b - 0.5))
    return ((cx + off[:, 0]) % L) + L * ((cy + off[:, 1]) % L)


def omega_cluster(Th, g):
    return omega(np.linalg.eigvalsh(bdg(hc, ci, cj, cd, psi_sites(Th, g), Lc * Lc)))


Th = np.zeros(NB) if a.start == "ordered" else rng.uniform(0, 2 * np.pi, NB)

if a.test:
    Th = rng.normal(0, 0.7, NB)
    for _ in range(6):
        B = rng.integers(NB); new = Th.copy(); new[B] += rng.uniform(-1.5, 1.5); g = cluster_sites(B)
        df = omega_full(new, hA[0]) - omega_full(Th, hA[0]); dc = omega_cluster(new, g) - omega_cluster(Th, g)
        print(f"block {B}: dOmega full {df:+.5f}  cluster(Lc={Lc}) {dc:+.5f}")
    t0 = time.time(); omega_cluster(Th, cluster_sites(0)); t1 = time.time(); stiffness_terms(Th); t2 = time.time()
    print(f"mu={mu:.4f} rho_MF(0)={rho_uniform(0):.4f}; cluster eval {1e3*(t1-t0):.1f} ms, full stiffness {t2-t1:.1f} s")
    sys.exit()

print(f"L={L} b={b} (coarse {Lb}x{Lb}) T={T} Db={Db} mu={mu:.4f} Lc={Lc}; rho_MF(0)={rho_uniform(0):.4f} rho_MF(T)={rho_uniform(T):.4f}", flush=True)
step = 1.0; acc = tries = 0; meas = []; t0 = time.time()
cbi, cbj = np.arange(NB), np.array([site(B % Lb + 1, B // Lb, Lb) for B in range(NB)])
for sw in range(a.sweeps):
    for B in rng.permutation(NB):
        g = cluster_sites(B); o_old = omega_cluster(Th, g)
        old = Th[B]; Th[B] = old + rng.uniform(-step, step); o_new = omega_cluster(Th, g); tries += 1
        if o_new <= o_old or rng.random() < np.exp(-beta * (o_new - o_old)): acc += 1
        else: Th[B] = old
    if sw < a.therm and (sw + 1) % 10 == 0:
        r = acc / tries; step = min(np.pi, step * (1.25 if r > 0.45 else 0.8 if r < 0.35 else 1.0)); acc = tries = 0
    if sw >= a.therm and (sw + 1) % a.every == 0:
        o0, ((dx, ddx), (dy, ddy)) = stiffness_terms(Th)
        meas.append((o0, dx, ddx, dy, ddy, abs(np.mean(np.exp(1j * Th))), np.mean(np.cos(Th[cbj] - Th[cbi])),
                     np.mean(np.abs(psi_sites(Th)))))
        M = np.array(meas)
        r = lambda c1, c2: (np.mean(M[:, c2]) - beta * np.var(M[:, c1])) / (4 * N)
        print(f"sw {sw+1} acc {acc/max(tries,1):.2f} step {step:.2f} |m| {M[-1,5]:.3f} cosB {M[-1,6]:.3f} |psi| {M[-1,7]:.3f} "
              f"rho_x {r(1,2):.4f} rho_y {r(3,4):.4f} (n={len(M)}, {time.time()-t0:.0f}s)", flush=True)
M = np.array(meas); nb = 5; bl = np.array_split(np.arange(len(M)), nb)
rb = lambda c1, c2, idx: (np.mean(M[idx, c2]) - beta * np.var(M[idx, c1])) / (4 * N)
allr = np.arange(len(M))
bavg = [(rb(1, 2, q) + rb(3, 4, q)) / 2 for q in bl]
res = dict(L=L, b=b, T=T, Db=Db, mu=mu, n=a.n, tp=a.tp, tpp=a.tpp, Lc=Lc, sweeps=a.sweeps, therm=a.therm, nmeas=len(M),
           rho_x=rb(1, 2, allr), rho_y=rb(3, 4, allr), rho=(rb(1, 2, allr) + rb(3, 4, allr)) / 2,
           drho=float(np.std(bavg) / np.sqrt(nb - 1)), m=float(np.mean(M[:, 5])), cosB=float(np.mean(M[:, 6])),
           psi=float(np.mean(M[:, 7])), rho_MF0=rho_uniform(0), rho_MFT=rho_uniform(T), time=time.time() - t0)
print(json.dumps(res)); json.dump(res, open(a.tag + ".json", "w"))
