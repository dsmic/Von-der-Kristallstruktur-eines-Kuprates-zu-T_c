"""Cellular DMFT for the Hubbard model on a 2x2 plaquette with d-wave superconductivity at T = 0, exact diagonalisation solver (Lanczos). Purpose: reproduce and extend Wang et al., arXiv:2611.39040
(their solver: 24 bath spin orbitals, 6 per cluster momentum; here 4 per cluster momentum, 16 in total), stiffness for comparison with the VAFQMC values.
Nambu orbitals psi = (c_R up, c^dag_R down), R = 0..3 = (0,0), (1,0), (0,1), (1,1): U n_up n_dn = U n_up (1 - ntilde), the Nambu particle number is conserved (12 of 24 for the ground state).
Bath: for each cluster momentum K poles in pairs, (eps, (v1, v2)) and (-eps, (v2, -v1)) (singlet pairing, spin symmetry); v2 = 0 for K = (0,0), (pi,pi); (0,pi) = (pi,0) with v2 -> -v2 (d wave).
No antiferromagnetism. Lattice: G(k) = [i w - h(k) - Sigma(i w)]^-1, h(k) = (t(k) - mu) tau_3, k in the reduced zone. Loop: Sigma -> G_loc -> hybridisation -> fit of the bath -> ED.
Stiffness (D_s = 1/Nc d2 Omega / dA2, rho = D_s / 4): J(A) = 1/Nc sum_k int dw/2pi Tr[v(k, A) G(k, A)] with Peierls phases on the hopping and on the normal self-energy (gauge covariant twist of
Sigma, Wang et al.: a few per cent from the full self-consistent response).
Usage: python cdmft.py tp tpp doping out.json [U] [start.json]   (environment: NBK bath poles pairs per K (2), WC fit cutoff, ITER, MIX)"""
import sys, os, json, time
import warnings; warnings.simplefilter("ignore")
import numpy as np, numba as nb
from scipy.optimize import least_squares
R = np.array([(0, 0), (1, 0), (0, 1), (1, 1)]); KS = np.array([(0, 0), (np.pi, np.pi), (np.pi, 0), (0, np.pi)]); PH = np.cos(R @ KS.T) / 2; SW = os.environ.get("PAIR", "d") == "s"; PK = (0, 1, 2) if SW else (2,)   # PAIR=s: on-site pairing (attractive U), all cluster momenta paired with the same sign; PH[R, K]: cluster orbital c_K = sum_R PH c_R
HOP = lambda tp, tpp: [((dx, dy), -t) for t, L in ((1., [(1, 0), (-1, 0), (0, 1), (0, -1)]), (tp, [(1, 1), (1, -1), (-1, 1), (-1, -1)]), (tpp, [(2, 0), (-2, 0), (0, 2), (0, -2)])) for dx, dy in L if t]
SGN = 1 if SW else -1   # sign of the pairing at (0, pi) relative to (pi, 0)
def tmat(kx, ky, tp, tpp, A=0., d=0):   # (nk, 4, 4): hopping R' -> R with superlattice phases exp(-i k.X); Peierls phase exp(-i A dx), d: derivative with respect to A
    M = np.zeros((len(kx), 4, 4), complex)
    for (dx, dy), t in HOP(tp, tpp):
        for j, (x, y) in enumerate(R):
            X, Y = x + dx, y + dy; i = (X % 2) + 2 * (Y % 2); M[:, i, j] += t * np.exp(-1j * (kx * (X - X % 2) + ky * (Y - Y % 2))) * np.exp(-1j * A * dx) * (-1j * dx) ** d
    return M
# --- exact diagonalisation -------------------------------------------------------------------------------------------------------------------------------------------------------------
@nb.njit(cache=True)
def states(n, m):
    out = [np.int64(0) for _ in range(0)]; s = (1 << m) - 1
    while s < (1 << n): out.append(s); c = s & -s; r = s + c; s = (((r ^ s) >> 2) // c) | r
    return np.array(out, np.int32)
@nb.njit(parallel=True, cache=True)
def connect(st, idx, pi, pj):   # hops j -> i for the pairs (i, j), i != j, both directions listed; fixed maximal row length
    n = len(st); P = len(pi); nz = np.zeros(n, np.int64)
    for k in nb.prange(n):
        s = st[k]; c = 0
        for p in range(P): c += ((s >> pi[p]) & 1) and not ((s >> pj[p]) & 1)
        nz[k] = c
    ptr = np.zeros(n + 1, np.int64); ptr[1:] = np.cumsum(nz); col = np.empty(ptr[-1], np.int32); pid = np.empty(ptr[-1], np.int16)
    for k in nb.prange(n):
        s = st[k]; c = ptr[k]
        for p in range(P):   # <s| c_i^dag c_j |s'>: s has i, not j
            i, j = pi[p], pj[p]
            if ((s >> i) & 1) and not ((s >> j) & 1):
                s2 = s ^ (1 << i) ^ (1 << j); lo, hi = min(i, j), max(i, j); m = s & (((1 << hi) - 1) ^ ((1 << (lo + 1)) - 1)); q = 0
                while m: m &= m - 1; q += 1
                col[c] = idx[s2]; pid[c] = (p + 1) * (-1 if q & 1 else 1); c += 1
    return ptr, col, pid
@nb.njit(parallel=True, fastmath=True, cache=True)
def matvec(ptr, col, pid, tv, diag, v, w):   # w = H v
    for k in nb.prange(len(v)):
        a = diag[k] * v[k]
        for c in range(ptr[k], ptr[k + 1]): a += tv[pid[c]] * v[col[c]]    # tv[-p] = -tv[p] through negative indices
        w[k] = a
class Sector:
    def __init__(self, no, m, pi, pj):
        self.st = states(no, m); self.idx = np.full(1 << no, -1, np.int32); self.idx[self.st] = np.arange(len(self.st)); self.ptr, self.col, self.pid = connect(self.st, self.idx, pi, pj); self.no = no
    def set(self, h, U, pi, pj):
        P = len(pi); self.tv = np.zeros(2 * P + 1); self.tv[1:P + 1] = h[pi, pj]; self.tv[P + 1:] = -self.tv[1:P + 1][::-1]; occ = lambda i: ((self.st >> i) & 1).astype(float); self.diag = sum(h[i, i] * occ(i) for i in range(self.no)) + U * sum(occ(r) * (1 - occ(4 + r)) for r in range(4))
    def H(self, v): w = np.empty_like(v); matvec(self.ptr, self.col, self.pid, self.tv, self.diag, v, w); return w
def ground(S, v0=None, tol=1e-11, nmax=400):
    v = np.random.default_rng(1).standard_normal(len(S.st)) if v0 is None else v0 + 1e-3 / np.sqrt(len(v0)) * np.random.default_rng(2).standard_normal(len(v0)); E = 1e9
    for rep in range(12):   # restarted Lanczos, 60 vectors in memory
        Q = [v / np.linalg.norm(v)]; al, be = [], []
        for n in range(min(60, len(v) - 1)):
            w = S.H(Q[-1]); a = Q[-1] @ w; w -= a * Q[-1] + (be[-1] * Q[-2] if be else 0); al.append(a); b = np.linalg.norm(w)
            if b < 1e-12: break
            be.append(b); Q.append(w / b)
        e, c = np.linalg.eigh(np.diag(al) + np.diag(be[:len(al) - 1], 1) + np.diag(be[:len(al) - 1], -1)); v = sum(x * q for x, q in zip(c[:, 0], Q)); v /= np.linalg.norm(v); Eo, E = E, e[0]
        if abs(E - Eo) < tol * max(1, abs(E)) or len(al) < 60 and rep: break
    return E, v, np.linalg.norm(S.H(v) - E * v)
@nb.njit(parallel=True, cache=True)
def apply(st, idx2, v, comb, dag, out):   # sum_o comb[o] psi_o (dag: psi_o^dag) |v>, orbitals o = 0..7
    for k in range(len(st)):
        s = st[k]
        for o in range(len(comb)):
            if comb[o] != 0. and ((s >> o) & 1) != dag:
                m = s & ((1 << o) - 1); q = 0
                while m: m &= m - 1; q += 1
                out[idx2[s ^ (1 << o)]] += comb[o] * v[k] * (-1. if q & 1 else 1.)
def cfrac(S, v, n=150):   # Lanczos coefficients of <v| 1/(z - H) |v>
    b0 = np.linalg.norm(v); al, be = [], []
    if b0 < 1e-12: return 0., np.zeros(1), np.zeros(0)
    q, qo = v / b0, 0 * v
    for i in range(n):
        w = S.H(q); a = q @ w; w -= a * q + (be[-1] * qo if be else 0); al.append(a); b = np.linalg.norm(w)
        if b < 1e-10 or i == n - 1: break
        be.append(b); qo, q = q, w / b
    return b0 ** 2, np.array(al), np.array(be)
def ev(cf, z, sg, E0):   # sg = +1: <v|1/(z + E0 - H)|v>, -1: <v|1/(z - E0 + H)|v>
    n, a, b = cf; x = (z + E0 if sg > 0 else -z + E0).astype(complex)
    if n == 0: return 0 * x
    f = 0j
    for i in range(len(a) - 1, -1, -1): f = (b[i] ** 2 if i < len(b) else 0) / (x - a[i] - f) if False else 1 / (x - a[i] - ((b[i] ** 2) * f if i < len(b) else 0))
    return n * f * sg
class Impurity:
    """bath: list of (K index, eps, v1, v2) Nambu poles."""
    def __init__(self, nbath):
        self.no = 8 + nbath; no = self.no; pr = [(i, j) for i in range(8) for j in range(8) if i != j and (i < 4) == (j < 4)] + [p for i in range(8) for j in range(8, no) for p in ((i, j), (j, i))]
        self.pi, self.pj = (np.array(t, np.int64) for t in zip(*pr)); self.S = {m: Sector(no, m, self.pi, self.pj) for m in (no // 2, no // 2 - 1, no // 2 + 1)}; self.v = None
    def solve(self, tc, mu, U, bath, nl=150):
        no, h = self.no, np.zeros((self.no, self.no)); h[:4, :4] = tc - mu * np.eye(4); h[4:8, 4:8] = -tc.T + mu * np.eye(4)
        for l, (K, e, v1, v2) in enumerate(bath): h[8 + l, 8 + l] = e; h[:4, 8 + l] = h[8 + l, :4] = v1 * PH[:, K]; h[4:8, 8 + l] = h[8 + l, 4:8] = v2 * PH[:, K]
        for S in self.S.values(): S.set(h, U, self.pi, self.pj)
        m = no // 2; S = self.S[m]; E0, v, res = ground(S, self.v); self.v = v; occ = np.array([((S.st >> o) & 1) @ v ** 2 for o in range(8)]); n = occ[:4].mean() + 1 - occ[4:].mean(); dbl = np.mean([(((S.st >> r) & 1) * (1 - ((S.st >> (4 + r)) & 1))) @ v ** 2 for r in range(4)])
        cf = {}
        for K in (0, 1, 2):
            for nm, c1, c2 in (("1", 1., 0.), ("p", 1., 1.)) if K in PK else (("1", 1., 0.),):
                comb = np.concatenate([c1 * PH[:, K], c2 * PH[:, K]])
                for dag, m2, sg in ((1, m + 1, 1), (0, m - 1, -1)): o = np.zeros(len(self.S[m2].st)); apply(S.st, self.S[m2].idx, v, comb, dag, o); cf[K, nm, sg] = cfrac(self.S[m2], o, nl)
        self.cf, self.E0 = cf, E0; return dict(E0=E0, res=res, n=n, double=dbl)
    def G(self, z):   # Nambu 2x2 blocks for the four K: (4, nz, 2, 2), z on the imaginary axis
        g = lambda K, nm, x: ev(self.cf[K, nm, 1], x, 1, self.E0) + ev(self.cf[K, nm, -1], x, -1, self.E0); out = np.zeros((4, len(z), 2, 2), complex)
        for K in (0, 1, 2): out[K, :, 0, 0] = g(K, "1", z); out[K, :, 1, 1] = -g(K, "1", -z)
        for K in PK: out[K, :, 0, 1] = out[K, :, 1, 0] = (g(K, "p", z) - out[K, :, 0, 0] - out[K, :, 1, 1]) / 2
        out[3] = out[2] * np.array([[1, SGN], [SGN, 1]]); return out
# --- lattice -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
def poles(p, nbk):   # parameters (3 momenta x nbk x (eps, v1, v2)) -> Nambu poles
    p = p.reshape(3, nbk, 3); out = []
    for K in range(3):
        for e, a, b in p[K]:
            b = b if K in PK else 0.; out += [(K, e, a, b), (K, -e, b, -a)]
            if K == 2: out += [(3, e, a, SGN * b), (3, -e, SGN * b, -a)]
    return out
def hyb(p, z, nbk): D = np.zeros((4, len(z), 2, 2), complex); [D.__setitem__(K, D[K] + np.array([[a * a, a * b], [a * b, b * b]]) / (z - e)[:, None, None]) for K, e, a, b in poles(p, nbk)]; return D
def toR(B):   # K blocks (4, nz, 2, 2) -> (nz, 8, 8) site basis
    M = np.einsum("rk,kzab,sk->zarbs", PH, B, PH); return M.reshape(B.shape[1], 8, 8)
def toK(M): return np.einsum("rk,zarbs,sk->kzab", PH, M.reshape(len(M), 2, 4, 2, 4), PH)
def kgrid(n): k = (np.arange(n) + .5) * np.pi / n; return tuple(t.ravel() for t in np.meshgrid(k, k, indexing="ij"))
def hN(kx, ky, tp, tpp, mu, A=0., d=0):   # Nambu matrices (nk, 8, 8)
    H = np.zeros((len(kx), 8, 8), complex); e = np.eye(4) * mu if d == 0 else 0; H[:, :4, :4] = tmat(kx, ky, tp, tpp, A, d) - e; H[:, 4:, 4:] = -np.conj(tmat(-kx, -ky, tp, tpp, A, d)) + e; return H
def Gloc(z, Sig, tp, tpp, mu, nk): H = hN(*kgrid(nk), tp, tpp, mu); return np.stack([np.linalg.inv(zz * np.eye(8) - H - s).mean(0) for zz, s in zip(z, Sig)])
def mapw(n, s=1.):   # Gauss-Legendre points for int_0^inf dw
    x, g = np.polynomial.legendre.leggauss(n); u = (x + 1) / 2; return s * u / (1 - u), g / 2 * s / (1 - u) ** 2
def current(Sf, tp, tpp, mu, A, nk, nw=80):   # J_x(A) per site: 1/Nc sum_k int dw/2pi Tr v G, twisted normal self-energy
    w, g = mapw(nw); Sig = toR(Sf(1j * w)); dx = R[:, None, 0] - R[None, :, 0]; f = np.exp(-1j * A * dx); Sig[:, :4, :4] *= f; Sig[:, 4:, 4:] *= np.conj(f); k = kgrid(nk); kx = np.concatenate([k[0], -k[0]]); ky = np.concatenate([k[1], k[1]]); H, V = hN(kx, ky, tp, tpp, mu, A), hN(kx, ky, tp, tpp, mu, A, 1); J = 0.
    for ww, gg, s in zip(w, g, Sig): J += gg / np.pi * np.real(np.einsum("kij,kji->", V, np.linalg.inv(1j * ww * np.eye(8) - H - s))) / len(kx)
    return J / 4
def stiffness(Sf, tp, tpp, mu, nk=32, nw=480, scale=.5):   # nw = 120 fails where a k point lies within ~5e-4 of a node (wb_125_nk64: rho -0.17 ... 0.11 instead of 0.0588)
    """dJ/dA at A = 0: 1/Nc sum_k int dw/2pi Tr[v' G + v G (v + Sigma') G], Sigma' = derivative of the twisted self-energy. (A finite A shifts quasiparticles through the nodes: J has a term ~ A |A|.)"""
    w, g = mapw(nw, scale); Sig = toR(Sf(1j * w)); dx = (R[:, None, 0] - R[None, :, 0]).astype(float); dS = 0 * Sig; dS[:, :4, :4] = -1j * dx * Sig[:, :4, :4]; dS[:, 4:, 4:] = 1j * dx * Sig[:, 4:, 4:]
    k = kgrid(nk); kx = np.concatenate([k[0], -k[0]]); ky = np.concatenate([k[1], k[1]]); H, V, V2 = (hN(kx, ky, tp, tpp, mu, 0., d) for d in (0, 1, 2)); D = 0.
    for ww, gg, s, ds in zip(w, g, Sig, dS): G = np.linalg.inv(1j * ww * np.eye(8) - H - s); D += gg / np.pi * np.real(np.einsum("kij,kji->", V2, G) + np.einsum("kij,kji->", V @ G, (V + ds) @ G)) / len(kx)
    return D / 4
def density(Sf, tp, tpp, mu, nk=24, nw=80):   # lattice density per site and anomalous average <c_R up c_R+x dn>
    w, g = mapw(nw); G = Gloc(1j * w, toR(Sf(1j * w)), tp, tpp, mu, nk); O = np.einsum("w,wij->ij", g, G.real) / np.pi; n = 1 + (np.trace(O[:4, :4]) - np.trace(O[4:, 4:])) / 4; return n, O[0, 5], O[0, 6]
NK = int(os.environ.get("NK", 64))   # k grid of the self-consistency loop (NK x NK in the reduced zone); until 25.12.2026 21:30 it was 12 (density) and 16 (G), too coarse near the van Hove point
TOL = float(os.environ.get("TOL", 2e-4)); KAPPA = float(os.environ.get("KAPPA", 8)); ANDERSON = int(os.environ.get("ANDERSON", 0))   # convergence limit for the change of the hybridisation; depth of the Anderson mixing (0: linear mixing)
def tcluster(tp, tpp):   # hopping inside the plaquette (cdmft_dca.py replaces it by the average of the band over the momentum patches)
    tc = np.zeros((4, 4))
    for (dx, dy), t in HOP(tp, tpp):
        for j, (a, b) in enumerate(R):
            if 0 <= a + dx < 2 and 0 <= b + dy < 2: tc[a + dx + 2 * (b + dy), j] += t
    return tc
def run(tp, tpp, x, U=8., nbk=2, wc=None, beta=50., it=40, mix=.5, start=None, mu=None, fixmu=False, log=print, imp=None):
    wc = wc or 2.; beta = float(os.environ.get("BETA", beta)); wn = (2 * np.arange(int(wc * beta / 2 / np.pi) + 1) + 1) * np.pi / beta; z = 1j * wn; W = wn ** -float(os.environ.get("WP", .5)); tc = tmat(np.zeros(1), np.zeros(1), tp, tpp)[0].real * 0
    tc = tcluster(tp, tpp); p = np.array(start) if start is not None else np.array([[[-1.2, .7, 0], [.6, .5, 0]], [[1.2, .7, 0], [-.4, .5, 0]], [[-.35, .5, .15], [.5, .5, .15]]])[:, :nbk].ravel(); mu = mu if mu is not None else 1.8; imp = imp or Impurity(8 * nbk); t0 = time.time(); hist = []; mus = []; XF = []
    dm = lambda s: tc - s * np.eye(4)
    for i in range(it):
        q = imp.solve(tc, mu, U, poles(p, nbk)); hc = np.zeros((8, 8)); hc[:4, :4] = tc - mu * np.eye(4); hc[4:, 4:] = -tc + mu * np.eye(4); hK = toK(hc[None])[:, 0]; Dp = p.copy(); mm = mu
        Sf = lambda zz, Dp=Dp, hK=hK: zz[None, :, None, None] * np.eye(2) - hK[:, None] - hyb(Dp, zz, nbk) - np.linalg.inv(imp.G(zz))
        nl, dxa, dya = density(Sf, tp, tpp, mu, NK, 80); S = Sf(z); GR = Gloc(z, toR(S), tp, tpp, mu, NK); G0i = np.linalg.inv(toK(GR)) + S; D = z[None, :, None, None] * np.eye(2) - hK[:, None] - G0i
        def cost(y): d = (hyb(y, z, nbk) - D)[:3] * W[None, :, None, None]; return np.concatenate([d.real.ravel(), d.imag.ravel()])
        best = min((least_squares(cost, s, method="trf", max_nfev=400) for s in (p, p * (1 + .15 * np.random.default_rng(i).standard_normal(len(p))))), key=lambda r: r.cost); pn = best.x.copy(); pn.reshape(3, nbk, 3)[[K for K in range(3) if K not in PK], :, 2] = 0
        err = np.sqrt(np.mean((hyb(pn, z, nbk) - hyb(p, z, nbk))[:3].__abs__() ** 2)); hist.append(dict(it=i, mu=mu, n_imp=q["n"], n_lat=nl, pair=dxa, change=err, fit=float(np.sqrt(best.cost)), E0=q["E0"], double=q["double"]))
        log(f"it {i:2d} mu {mu:.4f} n {q['n']:.4f} (lattice {nl:.4f}) <cc> {dxa:+.4f} {dya:+.4f} d {q['double']:.4f} change {err:.2e} fit {np.sqrt(best.cost):.2e} res {q['res']:.0e} ({time.time() - t0:.0f} s)")
        if err < TOL and (fixmu or abs(nl - 1 + x) < 5e-4): break
        if ANDERSON and not fixmu:   # joint Anderson mixing of the bath parameters and mu; residuals measured in the hybridisation and in KAPPA (n_target - n) for mu (d mu / d n ~ 8 for U = 8, ~ 1 for U = -4)
            f = np.append(pn - p, KAPPA * (1 - x - nl)); m = (hyb(pn, z, nbk) - hyb(p, z, nbk))[:3].ravel(); XF.append((np.append(p, mu), f, np.concatenate([m.real, m.imag, [f[-1] * np.sqrt(len(m)) * .1]]))); del XF[:-ANDERSON - 1]; y = XF[-1][0]; d = mix * f
            if len(XF) > 1: dX, dF, dM = (np.stack([XF[-1][k] - o[k] for o in XF[:-1]], 1) for k in range(3)); g = np.linalg.lstsq(dM, XF[-1][2], rcond=1e-3)[0]; e = d - (dX + mix * dF) @ g; d = e if np.linalg.norm(e[:-1]) < 5 * np.linalg.norm(f[:-1]) + 1e-3 else d
            p = p + d[:-1]; mu += np.clip(d[-1], -.15, .15); continue
        p = mix * pn + (1 - mix) * p
        if not fixmu: mus.append((mu, nl)); sl = 8. if len(mus) < 3 or abs(mus[-1][0] - mus[-2][0]) < 1e-4 else np.clip((mus[-1][0] - mus[-2][0]) / (mus[-1][1] - mus[-2][1] + 1e-12), 2., 14.); mu += np.clip(.5 * sl * (1 - x - nl), -.25, .25)
    return dict(p=Dp.tolist(), mu=mm, hist=hist, tp=tp, tpp=tpp, U=U, x=x, nbk=nbk, wc=wc), Sf, imp
if __name__ == "__main__":
    tp, tpp, x = map(float, sys.argv[1:4]); out = sys.argv[4]; U = float(sys.argv[5]) if len(sys.argv) > 5 else 8.; st = json.load(open(sys.argv[6])) if len(sys.argv) > 6 else None; e = os.environ.get
    r, Sf, imp = run(tp, tpp, x, U, int(e("NBK", 2)), float(e("WC", 2.)), it=int(e("ITER", 40)), mix=float(e("MIX", .5)), start=st and st["p"], mu=st and st["mu"], log=lambda s: print(s, flush=True)); mu = r["mu"]
    r["Ds"] = {f"nk{nk}": stiffness(Sf, tp, tpp, mu, nk) for nk in (16, 32, 48)}; r["density"] = density(Sf, tp, tpp, mu, 32); s0 = Sf(1j * np.array([.02, .06])); r["Z_antinode"] = float(1 / (1 - s0[2, 0, 0, 0].imag / .02)); r["Sigma_an"] = float(s0[2, 0, 0, 1].real); r["gap_antinode"] = r["Z_antinode"] * r["Sigma_an"]
    json.dump(r, open(out, "w")); print("D_s", {k: round(v, 4) for k, v in r["Ds"].items()}, " rho = D_s / 4 =", round(r["Ds"]["nk48"] / 4, 4), " n, <cc>", np.round(r["density"], 4), " Z", round(r["Z_antinode"], 3), "gap", round(r["gap_antinode"], 4))
