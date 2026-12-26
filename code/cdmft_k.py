"""Exact diagonalisation solver for cdmft.py in cluster momentum space (4 times smaller sectors, ~21 instead of ~75 matrix elements per state): 24 bath spin orbitals (6 per cluster momentum, NBK = 3, as Wang et
al., arXiv:2611.39040) have 1.5e8 states. Orbitals 0-3: a_K = c_K up, 4-7: b_K = c^dag_K down, then the bath poles, each coupled to one K only. The labels K = (0,0), (pi,pi), (pi,0), (0,pi) form the group
Z2 x Z2 (XOR of 00, 11, 10, 01), the total label Q is conserved. U sum_R n_R (1 - ntilde_R) = U N_a - U/4 sum_(k1^k2^k3^k4 = 0) a^dag_k1 a_k2 b^dag_k3 b_k4. Matrix elements are computed on the fly, states
are ranked with two tables (upper and lower 16 bits). Same loop, lattice and stiffness as cdmft.py. Usage: as cdmft.py, NBK=3 by default; a start file with fewer poles is extended.
Test: python cdmft_k.py test"""
import warnings; warnings.simplefilter("ignore")
import sys, os, json, time
import numpy as np, numba as nb
import cdmft as c
LAB = np.array([0, 3, 2, 1]); B16 = np.uint32(65535)
@nb.njit(cache=True)
def tables(no, lab):   # number, momentum label and parity of all 16-bit words (lower / upper half of the orbitals)
    n = 1 << 16; pc = np.zeros(n, np.int64); par = np.zeros(n, np.int8); ql, qh = np.zeros(n, np.int64), np.zeros(n, np.int64)
    for s in range(1, n):
        i = 0
        while not (s >> i) & 1: i += 1
        r = s & (s - 1); pc[s] = pc[r] + 1; par[s] = 1 - par[r]; ql[s] = ql[r] ^ lab[i]; qh[s] = qh[r] ^ (lab[i + 16] if i + 16 < no else 0)
    return pc, par, ql, qh
@nb.njit(cache=True)
def basis(no, m, Q, pc, ql, qh):
    nlo = 1 << min(no, 16); nhi = 1 << max(no - 16, 0); grp = np.zeros((18, 4), np.int64); rank = np.zeros(1 << 16, np.int64)
    for s in range(nlo): rank[s] = grp[pc[s], ql[s]]; grp[pc[s], ql[s]] += 1
    base = np.full(nhi, -1, np.int64); d = 0
    for h in range(nhi):
        r = m - pc[h]
        if 0 <= r <= 16: base[h] = d; d += grp[r, Q ^ qh[h]]
    st = np.zeros(d, np.uint32)
    for h in range(nhi):
        if base[h] >= 0:
            for s in range(nlo):
                if pc[s] == m - pc[h] and ql[s] == Q ^ qh[h]: st[base[h] + rank[s]] = (h << 16) | s
    return st, base, rank
@nb.njit(parallel=True, fastmath=True, cache=True)
def hv(st, base, rank, par, e, mi, mj, t, btw, ai, aj, abt, bi, bj, bbt, U, v, w):
    """w = H v; hops (mi, mj) with masks of the orbitals in between (btw); two-body terms a: ai <-> aj, b: bi <-> bj (bit pairs, both occupations antiparallel), amplitude -U/4."""
    one = np.uint32(1); P, T, no = len(mi), len(ai), len(e)
    for k in nb.prange(len(st)):
        s = st[k]; d = 0.; na = nb_ = 0
        for o in range(no):
            if (s >> np.uint32(o)) & one: d += e[o]
        for o in range(4): na += (s >> np.uint32(o)) & one; nb_ += (s >> np.uint32(4 + o)) & one
        x = (d + U * na - .25 * U * na * nb_) * v[k]
        for p in range(P):   # the pair is hermitian and real: element <s|H|s'> with s' = s with both bits flipped
            f = mi[p] | mj[p]; y = s & f
            if y != 0 and y != f: s2 = s ^ f; b = s & btw[p]; q = par[b & B16] ^ par[b >> np.uint32(16)]; j = base[s2 >> np.uint32(16)] + rank[s2 & B16]; x += (-t[p] if q else t[p]) * v[j]
        z = 0.
        for p in range(T):
            f, g = ai[p] | aj[p], bi[p] | bj[p]; y, u = s & f, s & g
            if y != 0 and y != f and u != 0 and u != g: s2 = s ^ f ^ g; q = par[s & abt[p]] ^ par[s & bbt[p]]; j = base[s2 >> np.uint32(16)] + rank[s2 & B16]; z += -v[j] if q else v[j]
        w[k] = x - .25 * U * z
@nb.njit(parallel=True, cache=True)
def add(st2, base, rank, par, o, dag, co, v, out):   # out(s2) += co <s2| psi_o^(dag) |s>, looping over the final states
    bit = np.uint32(1) << np.uint32(o)
    for k in nb.prange(len(st2)):
        s2 = st2[k]
        if ((s2 & bit) != 0) == dag: s = s2 ^ bit; b = s & (bit - np.uint32(1)); q = par[b & B16] ^ par[b >> np.uint32(16)]; out[k] += (-co if q else co) * v[base[s >> np.uint32(16)] + rank[s & B16]]
class Sec:
    def __init__(self, I, m, Q): self.I = I; self.st, self.base, self.rank = basis(I.no, m, Q, I.pc, I.ql, I.qh)
    def H(self, v): w = np.empty_like(v); I = self.I; hv(self.st, self.base, self.rank, I.par, I.e, *I.hop, *I.two, I.U, v, w); return w
def ground(S, v0, nv, tol=1e-10):
    n = len(S.st); v = np.random.default_rng(1).standard_normal(n) if v0 is None else v0 + 1e-3 / np.sqrt(n) * np.random.default_rng(2).standard_normal(n); E = 1e9; tot = 0
    for rep in range(40):
        Q = [v / np.linalg.norm(v)]; al, be = [], []
        for i in range(nv):
            w = S.H(Q[-1]); tot += 1; a = Q[-1] @ w; w -= a * Q[-1]; w -= be[-1] * Q[-2] if be else 0; al.append(a); b = np.linalg.norm(w)
            if i == nv - 1 or b < 1e-11: break
            be.append(b); w /= b; Q.append(w)
        e, y = np.linalg.eigh(np.diag(al) + np.diag(be[:len(al) - 1], 1) + np.diag(be[:len(al) - 1], -1)); v = y[0, 0] * Q[0]
        for x, q in zip(y[1:, 0], Q[1:]): v += x * q
        del Q; v /= np.linalg.norm(v); r = abs(b * y[-1, 0]); Eo, E = E, e[0]
        if r < 3e-6 and abs(E - Eo) < tol * abs(E): break
    return E, v, r, tot
class Impurity:
    def __init__(self, nbath): self.no = 8 + nbath; self.v = None; self.S = {}; self.Q = None
    def sec(self, m, Q, keep=True):
        if (m, Q) in self.S: return self.S[m, Q]
        s = Sec(self, m, Q)
        if keep: self.S[m, Q] = s
        return s
    def solve(self, tc, mu, U, bath, nl=None):
        no = self.no; ek = np.diag(c.PH.T @ (tc - mu * np.eye(4)) @ c.PH); u = lambda x: np.array(x, np.uint32); lab = np.concatenate([LAB, LAB, [LAB[b[0]] for b in bath]]); btw = lambda i, j: ((1 << max(i, j)) - 1) ^ ((1 << (min(i, j) + 1)) - 1)
        if not self.S: self.pc, self.par, self.ql, self.qh = tables(no, lab); self.lab = lab
        assert (lab == self.lab).all(); self.U = U; self.e = np.concatenate([ek, -ek, [b[1] for b in bath]]); hop = [(K, 8 + l, a) for l, (K, _, a, _) in enumerate(bath) if a] + [(4 + K, 8 + l, b) for l, (K, _, _, b) in enumerate(bath) if b]
        self.hop = u([1 << i for i, j, t in hop]), u([1 << j for i, j, t in hop]), np.array([t for i, j, t in hop], float), u([btw(i, j) for i, j, t in hop])
        two = [(i, j, 4 + k, 4 + l) for i in range(4) for j in range(i + 1, 4) for k in range(4) for l in range(k + 1, 4) if LAB[i] ^ LAB[j] ^ LAB[k] ^ LAB[l] == 0]   # each unordered pair: all orientations of both hops
        self.two = u([1 << a for a, *_ in two]), u([1 << b for _, b, *_ in two]), u([btw(a, b) for a, b, *_ in two]), u([1 << x[2] for x in two]), u([1 << x[3] for x in two]), u([btw(x[2], x[3]) for x in two])
        m = no // 2; big = no > 26; nv = 24 if big else 60; nl = nl or (110 if big else 150)
        if self.Q is None:   # momentum of the ground state: all four sectors once (small bath) or Q = 0, checked for the small bath
            es = [ground(self.sec(m, q, False), None, nv)[0] for q in range(4)] if not big else [0, 1, 1, 1]; self.Q = int(np.argmin(es)); self.es = es
        S = self.sec(m, self.Q); E0, v, res, nst = ground(S, self.v, nv); self.v = v; p2 = v * v; occ = [p2[(S.st >> np.uint32(o)) & np.uint32(1) == 1].sum() for o in range(8)]; n = 1 + (sum(occ[:4]) - sum(occ[4:])) / 4
        e, h = self.e, self.hop; self.e, self.hop = 0 * e, tuple(x[:0] for x in h); dbl = v @ S.H(v) / (4 * U) if U else 0.; self.e, self.hop = e, h; cf = {}
        for K in (0, 1, 2):
            for sg, m2 in ((1, m + 1), (-1, m - 1)):
                S2 = self.sec(m2, self.Q ^ LAB[K], not big)
                for nm, comb in (("1", ((K, 1.),)), ("p", ((K, 1.), (4 + K, 1.)))) if K in c.PK else (("1", ((K, 1.),)),):
                    o = np.zeros(len(S2.st)); [add(S2.st, S.base, S.rank, self.par, x, sg > 0, y, v, o) for x, y in comb]; cf[K, nm, sg] = c.cfrac(S2, o, nl)
                del S2
        self.cf, self.E0 = cf, E0; self.steps = nst; return dict(E0=E0, res=res, n=n, double=dbl)
    G = c.Impurity.G
def extend(p, nbk):   # start values with more poles per momentum
    p = np.array(p).reshape(3, -1, 3)
    while p.shape[1] < nbk: p = np.concatenate([p, np.stack([[[x[:, 0].mean() * .3 + (.15 if K == 2 else 0.), .15, .05 if K == 2 else 0.]] for K, x in enumerate(p)])], 1)
    return p.ravel()
if __name__ == "__main__" and sys.argv[1] == "test":
    rng = np.random.default_rng(0); tc = -np.array([[0, 1, 1, 0], [1, 0, 0, 1], [1, 0, 0, 1], [0, 1, 1, 0.]]) + .3 * np.fliplr(np.eye(4)); z = 1j * np.array([.1, .5, 2.]); nbk = int(sys.argv[2]) if len(sys.argv) > 2 else 2
    for t in range(2):
        p = rng.standard_normal(9 * nbk) * .6; b = c.poles(p, nbk); A, B = c.Impurity(8 * nbk), Impurity(8 * nbk); t0 = time.time(); q = A.solve(tc, 1.7, 8., b, 150); t1 = time.time(); r = B.solve(tc, 1.7, 8., b, 150); t2 = time.time(); r = B.solve(tc, 1.7, 8., b, 150); t3 = time.time()
        print(f"E0 {q['E0']:.9f} {r['E0']:.9f}  n {q['n']:.8f} {r['n']:.8f}  double {q['double']:.8f} {r['double']:.8f}  Green's function deviation {np.abs(A.G(z) - B.G(z)).max():.1e}  sectors {np.round(B.es, 4)}  ({t1 - t0:.0f} s, {t2 - t1:.0f} s, again {t3 - t2:.0f} s)", flush=True)
elif __name__ == "__main__":
    tp, tpp, x = map(float, sys.argv[1:4]); out = sys.argv[4]; U = float(sys.argv[5]) if len(sys.argv) > 5 else 8.; st = json.load(open(sys.argv[6])) if len(sys.argv) > 6 else None; e = os.environ.get; nbk = int(e("NBK", 3)); log = lambda s: print(s, flush=True)
    r, Sf, imp = c.run(tp, tpp, x, U, nbk, float(e("WC", 2.)), it=int(e("ITER", 25)), mix=float(e("MIX", .6)), start=st and extend(st["p"], nbk), mu=st and st["mu"], log=log, imp=Impurity(8 * nbk)); mu = r["mu"]
    r["solution"] = dict(E0=float(imp.E0), cf=[[K, nm, sg, float(v[0]), np.asarray(v[1]).tolist(), np.asarray(v[2]).tolist()] for (K, nm, sg), v in imp.cf.items()])   # Lanczos coefficients: G and Sigma at any frequency without solving again (cdmft_rho.py)
    json.dump(r, open(out + ".part", "w"))
    r["Ds"] = {f"nk{nk}": c.stiffness(Sf, tp, tpp, mu, nk) for nk in (16, 32, 48)}; r["density"] = c.density(Sf, tp, tpp, mu, 32); s0 = Sf(1j * np.array([.02, .06])); r["Z_antinode"] = float(1 / (1 - s0[2, 0, 0, 0].imag / .02)); r["Sigma_an"] = float(s0[2, 0, 0, 1].real); r["gap_antinode"] = r["Z_antinode"] * r["Sigma_an"]
    json.dump(r, open(out, "w")); print("D_s", {k: round(float(v), 4) for k, v in r["Ds"].items()}, " rho = D_s / 4 =", round(float(r["Ds"]["nk48"]) / 4, 4), " n, <cc>", np.round(r["density"], 4), " Z", round(r["Z_antinode"], 3), "gap", round(r["gap_antinode"], 4))
