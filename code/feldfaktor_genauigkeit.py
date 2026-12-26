"""Numbers for section 10.6 of notes/tutorial_feldfaktor.md. (A) and (B) need no data; (C) and (D) use the raw data of the runs (not in the repository) and are skipped without them.
(A) ring of 8 sites, 3+3 electrons, U 8, exact diagonalisation: theorem 3 (error = Lambda sin^2 theta), ideal projection, Kantorovich bound, theorem 5 (linear / quadratic errors)
(B) 4x4: spring model from the exact current spectrum (data/ed/hg44/cur_*.txt, binned) and the bound against all VAFQMC states
(C) 12x12: tail exponent of the single values (Hill estimator) from data/nqs/box_facn/*_smp.npz.   Usage: python feldfaktor_genauigkeit.py"""
import os, itertools
import numpy as np
R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
print("(A) ring"); L, n, U = 8, 3, 8.
st = [sum(1 << i for i in c) for c in itertools.combinations(range(L), n)]; ix = {s: k for k, s in enumerate(st)}; m = len(st)
def hop(A):
    M = np.zeros((m, m), complex)
    for k, s in enumerate(st):
        for i in range(L):
            j = (i + 1) % L
            if s >> i & 1 and not s >> j & 1:
                lo, hi = min(i, j), max(i, j); sg = (-1) ** bin(s & (((1 << hi) - 1) ^ ((1 << lo + 1) - 1))).count("1"); M[ix[s ^ (1 << i) ^ (1 << j)], k] += -sg * np.exp(1j * A)
    return M + M.conj().T
occ = np.array([[s >> i & 1 for i in range(L)] for s in st]); D = U * np.diag((occ @ occ.T).ravel()); I = np.eye(m)
H = lambda A: np.kron(hop(A), I) + np.kron(I, hop(A)) + D
e, V = np.linalg.eigh(H(0).real); P0 = V[:, 0]; dl = e - e[0]; d = 1e-3; Hk = lambda A: H(A) - D; J = Hk(np.pi / 2); Dia = Hk(np.pi);   # d/dA e^{iA} = e^{i(A + pi/2)}: exact derivatives
K = (P0 @ Dia @ P0).real; jn = (V.T @ (J @ P0)); w = np.abs(jn) ** 2; ok = w > 1e-12
lam = 2 * w[ok] / dl[ok]; Lam = lam.sum(); N4 = 4 * L; E2 = lambda A: np.linalg.eigvalsh(H(A))[0]; rho = (K - Lam) / N4; F2 = lambda h: (E2(h) - 2 * e[0] + E2(-h)) / h ** 2 / N4
print(f"gap {dl[1]:.3f}, lowest pole {dl[ok].min():.3f}; rho exact: E(A) {(4 * F2(.05) - F2(.1)) / 3:.7f}, spectrum {rho:.7f}; Lambda/4N {Lam / N4:.6f}")
def response(psi):   # psi(a): K, b, H of the family by finite differences -> rho_a, curvature, rho*
    h = 1e-2; p0 = psi(0.); q = lambda M, p: (p.conj() @ (M @ p)).real / (p.conj() @ p).real; H0 = H(0); b1 = lambda h: (q(J, psi(h)) - q(J, psi(-h))) / (2 * h); c1 = lambda h: (q(H0, psi(h)) - 2 * q(H0, p0) + q(H0, psi(-h))) / h ** 2; k = q(Dia, p0); b, c = (4 * b1(h / 2) - b1(h)) / 3, (4 * c1(h / 2) - c1(h)) / 3
    return np.array([k + b, k + 2 * b + c, k - b * b / c]) / N4, -b / c
def expH(A, t, p): x, W = np.linalg.eigh(H(A)); return W @ (np.exp(-t * (x - e[0])) * (W.conj().T @ p))
for t in (.25, .5, 1., 2.):
    r, g = response(lambda a: expH(a, t, P0.astype(complex))); f = 1 - np.exp(-t * dl[ok]); p = lam / Lam; s2 = 1 - (p @ f) ** 2 / (p @ f ** 2); mm = f.min() / f.max()
    print(f" tau {t}: rho_a {r[0]:.6f} curvature {r[1]:.6f} rho* {r[2]:.6f} g* {g:.3f} | theorem 3: {rho + Lam * s2 / N4:.6f}   errors: rho_a {r[0] - rho:.2e} curvature {r[1] - rho:.2e} rho* {r[2] - rho:.2e} bound {Lam * ((1 - mm) / (1 + mm)) ** 2 / N4:.2e}")
rng = np.random.default_rng(0); dn = V.T @ (Dia @ P0).real; dn[0] = 0; Q1, Q2 = np.abs(dn) > 1e-6, ok   # states that couple to the diamagnetic term / the current
z1, z2 = V[:, Q1] @ rng.standard_normal(Q1.sum()), V[:, Q2] @ rng.standard_normal(Q2.sum()); z1 /= np.linalg.norm(z1); z2 /= np.linalg.norm(z2)
def ex(a): x, W = np.linalg.eigh(H(a)); v = W[:, 0]; return v * np.exp(-1j * np.angle(P0 @ v))
C = {a: ex(a) for a in (0., .01, -.01, .005, -.005)}
for eta in (.1, .03, .01, .003, .001):
    r, g = response(lambda a: C[a] + eta * (z1 + 1j * a * z2)); print(f" theorem 5, eta {eta}: rho_a - rho {r[0] - rho:+.2e}   rho* - rho {r[2] - rho:+.2e}")
print("(B) 4x4")
S = dict(xu=(.1422, .7618, [0, .074, .179, .271, .327, .5, .875, 1], [0, .0269, .0415, .0514, .0558, .0651, .0799, .0835], .0588), hg=(.2429, .5977, [0, .047, .092, .269, .345, .843, 1], [0, .0048, .0085, .0205, .0239, .0396, .0430], .1999))
M = [("xu", "0.25, 3", .354, .0951, .0753, .0013), ("xu", "0.5, 4", .433, .0914, .0752, .0014), ("xu", "0.5, 12", .487, .0886, .0718, .0009), ("xu", "1, penalty 0.85", .575, .0860, .0703, .0009), ("xu", "0.75, 5", .679, .0780, .0674, .0022), ("xu", "1, penalty 0.7", .699, .0777, .0651, .0021), ("xu", "1, 6", .929, .0708, .0627, .0024),
     ("hg", "0.25, 3", .331, .2110, .2024, .0007), ("hg", "0.5, 4", .436, .2059, .2001, .0006), ("hg", "1, 6", .855, .1986, .1998, .0005)]
for s, nm, t, ra, rs, dr in M:
    K_, J2, sh, l, exr = S[s]; l = np.diff(l); E = J2 / 2 * np.diff(sh) / l; f = 1 - np.exp(-t * E); p = l / l.sum(); s2 = 1 - (p @ f) ** 2 / (p @ f ** 2); mm = f.min() / f.max()
    print(f" {s} tau {nm:18s} eff {t:.3f}: error rho_a measured {ra - exr:+.4f} model {l @ (1 - f):+.4f} | error rho* measured {rs - exr:+.4f}({dr:.4f}) model {l.sum() * s2:+.4f} bound {l.sum() * ((1 - mm) / (1 + mm)) ** 2:.4f}   g* model {(l @ f) / (l @ f ** 2):.2f}")
if not os.path.exists(os.path.join(R, "data", "nqs", "box_facn", "qxu_smp.npz")): print("no raw data: (C) and (D) skipped"); raise SystemExit
print("(C) tails")
for fn, mu, t in (("qxu", 0., "unpaired, real weights"), ("q35", 1.7, "paired, --phase 0.25")):
    Z = np.load(os.path.join(R, "data", "nqs", "box_facn", fn + "_smp.npz")); sg, el = Z["sg"], np.real(Z["el"]); sw = np.real(sg).sum(); E = np.sum(np.real(sg) * el) / sw; h = []; bb = []
    for k in ("X_x0", "X_y0"):
        X = Z[k]; NL = np.real(X[..., 7]) if mu else 0.; YN = X[..., 6] if mu else 0.; O = E - mu * (np.sum(np.real(sg) * NL) / sw if mu else 0.); h.append(np.real(sg * (X[..., 4] - mu * YN - O * X[..., 5])).ravel()); bb.append(np.real(sg * (X[..., 0] - X[..., 3])).ravel())
    for nm, v in (("H", np.concatenate(h)), ("b", np.concatenate(bb))):
        a = np.sort(np.abs(v - np.median(v)))[::-1]; hill = lambda k: 1 / np.mean(np.log(a[:k] / a[k])); print(f" {fn} ({t}) {nm}: {len(a)} values, std/median {v.std() / np.median(a):.1f}, Hill exponent k=0.2/0.5/1/2 %: " + " ".join(f"{hill(int(len(a) * q)):.2f}({hill(int(len(a) * q)) / np.sqrt(len(a) * q):.2f})" for q in (.002, .005, .01, .02)))
print("(D) error propagation and bias"); import sys; sys.path.insert(0, os.path.join(R, "code")); import json, glob; from fac_ana import pool, MU
fx = lambda k: os.path.join(R, "data", "nqs", k)
for nm, fs in (("xu 12x12, 3 blocks", sorted(glob.glob(fx("box_fac/xu_?.json")))), ("xu 12x12, block 1", [fx("box_fac/xu_1.json")]), ("paired tau 0.35", [fx("box_facn/q35.json")]), ("paired tau 0.5", [fx("box_facn/pf_0_0_1.json")])):
    v, dv, B, nf = pool(fs); T = B.sum(0); g = v[4]
    def kbh(S): X, K, Y1, Y2, E, *q = S[1:] / S[0]; YN, N = q if q else (0., 0.); return np.array([K, X - K, Y1 - MU * YN - (E - MU * N) * Y2]) / nf
    c0 = kbh(T); j = np.array([kbh(T - t) for t in B]); C2 = (len(B) - 1) * np.cov(j.T, bias=True); a = np.array([1, 2 * g, g * g]); u = np.array([0, 1, g])
    print(f" {nm}: rho* {v[3]:.4f}, jackknife {dv[3]:.4f}, linear propagation {np.sqrt(a @ C2 @ a):.4f}; parts K {np.sqrt(C2[0, 0]):.4f} 2g b {2 * g * np.sqrt(C2[1, 1]):.4f} g^2 H {g * g * np.sqrt(C2[2, 2]):.4f}; bias {-(u @ C2 @ u) / c0[2]:+.5f}")
