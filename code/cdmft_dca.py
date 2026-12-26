"""Dynamical cluster approximation on 2x2 (instead of cellular DMFT): the cluster is closed periodically, the self-energy Sigma_K is constant in each of the four patches of the Brillouin zone around K = (0,0), (pi,pi),
(pi,0), (0,pi). Solver, bath, fit and loop of cdmft.py / cdmft_k.py; only the band enters differently (tmat, tcluster). Purpose: does the open plaquette of cellular DMFT make the stiffness too small?
Stiffness: the normal self-energy follows the field like the band, Sigma_K(k + A) (gauge covariant). Inside a patch it does not change, at the patch boundaries k_x = +- pi/2 it jumps: strips of width A in which only the
particle or only the hole component changes its patch. Without the strips a Mott insulator would have a stiffness ('bulk').
Usage: as cdmft_k.py (NBK, BETA, WP, WC, ANDERSON, PAIR ...; SOLVER=gpu: solver of cdmft_gpu.py for 24 bath orbitals); python cdmft_dca.py rho result.json ..."""
import os, sys, json
import warnings; warnings.simplefilter("ignore")
import numpy as np, cdmft as c, cdmft_k as ck
def band(kx, ky, tp, tpp, d=0):   # band and its derivatives with respect to k_x
    X, Y = np.cos(ky), np.cos(2 * ky)
    if d == 0: return -2 * (np.cos(kx) + X) - 4 * tp * np.cos(kx) * X - 2 * tpp * (np.cos(2 * kx) + Y)
    if d == 1: return 2 * np.sin(kx) + 4 * tp * np.sin(kx) * X + 4 * tpp * np.sin(2 * kx)
    return 2 * np.cos(kx) + 4 * tp * np.cos(kx) * X + 8 * tpp * np.cos(2 * kx)
wrap = lambda k: (k + np.pi / 2) % np.pi - np.pi / 2
def tmat(kx, ky, tp, tpp, A=0., d=0): x, y = wrap(kx), wrap(ky); return np.einsum("iK,jK,Kk->kij", c.PH, c.PH, np.stack([band(Kx + x + A, Ky + y, tp, tpp, d) for Kx, Ky in c.KS])).astype(complex)
c.tmat = tmat; c.tcluster = lambda tp, tpp: tmat(*c.kgrid(c.NK), tp, tpp).mean(0).real
def sigK(r):   # Sigma_K(i w) of a stored solution, (4, nz, 2, 2)
    I = type("S", (), dict(G=c.Impurity.G))(); I.cf = {(K, nm, sg): (n, np.array(a), np.array(b)) for K, nm, sg, n, a, b in r["solution"]["cf"]}; I.E0 = r["solution"]["E0"]; p = np.array(r["p"]); hc = np.zeros((8, 8)); tc = c.tcluster(r["tp"], r["tpp"]) - r["mu"] * np.eye(4)
    hc[:4, :4] = tc; hc[4:, 4:] = -tc; hK = c.toK(hc[None])[:, 0]; return lambda z: z[None, :, None, None] * np.eye(2) - hK[:, None] - c.hyb(p, z, r["nbk"]) - np.linalg.inv(I.G(z))
def inv2(a, b, d): D = a * d - b * b; return d / D, -b / D, a / D   # inverse of symmetric 2x2 matrices
def rho(S, tp, tpp, mu, n=96, nw=480):   # stiffness / 4: (diamagnetic, bulk = dia + paramagnetic, strips), and the pair amplitude per x bond
    w, g = c.mapw(nw, .5); x = (np.arange(n) + .5) * np.pi / n - np.pi / 2; X, Y = (t.ravel() for t in np.meshgrid(x, x, indexing="ij")); s = S(1j * w); dia = para = pair = strip = 0.
    for K, (Kx, Ky) in enumerate(c.KS):
        e, v, v2 = (band(Kx + X, Ky + Y, tp, tpp, d) for d in (0, 1, 2)); e = e - mu
        for ww, gg, q in zip(w, g, s[K]):
            a, b, d = inv2(1j * ww - e - q[0, 0], -q[0, 1], 1j * ww + e - q[1, 1]); dia += gg / np.pi * (v2 * (a - d)).real.mean(); para += gg / np.pi * (v ** 2 * (a * a + 2 * b * b + d * d)).real.mean(); pair += gg / np.pi * (b * np.cos(Kx + X)).real.mean()
    inner, outer = {0.: 0, np.pi: 3}, {0.: 2, np.pi: 1}   # patch K index for K_x = 0 / pi and given K_y
    for Ky in (0., np.pi):
        i, o = inner[Ky], outer[Ky]; e, v = band(np.pi / 2, Ky + x, tp, tpp) - mu, band(np.pi / 2, Ky + x, tp, tpp, 1); f = lambda pp, hh, an, ww, m: (lambda a, b, d: a + d)(*inv2(1j * ww - e - s[pp][m, 0, 0], -s[an][m, 0, 1], 1j * ww + e - s[hh][m, 1, 1]))
        for m, (ww, gg) in enumerate(zip(w, g)):   # k_x = pi/2: inner side, particle -> outer; outer side, hole -> inner; k_x = -pi/2 (v -> -v): outer side, particle -> inner; inner side, hole -> outer
            strip += gg / np.pi * (v * ((f(o, i, i, ww, m) - f(i, i, i, ww, m)) + (f(o, i, o, ww, m) - f(o, o, o, ww, m)) - (f(i, o, o, ww, m) - f(o, o, o, ww, m)) - (f(i, o, i, ww, m) - f(i, i, i, ww, m)))).real.mean() / (2 * np.pi) / 2
    return np.array([dia / 4, (dia + para) / 4, strip]) / 4, pair / 4
def report(f):
    r = json.load(open(f)); S = sigK(r)
    for n in (64, 128): (dia, bulk, strip), pr = rho(S, r["tp"], r["tpp"], r["mu"], n); print(f"{os.path.basename(f)} doping {r['x']} grid {n}: rho {bulk + strip:.4f}  (diamagnetic {dia:.4f}, bulk {bulk:.4f}, strips {strip:+.4f})  pair amplitude per bond {pr:+.4f}", flush=True)
if __name__ == "__main__":
    if sys.argv[1] == "rho": [report(f) for f in sys.argv[2:]]; sys.exit()
    tp, tpp, x = map(float, sys.argv[1:4]); out = sys.argv[4]; U = float(sys.argv[5]) if len(sys.argv) > 5 else 8.; st = json.load(open(sys.argv[6])) if len(sys.argv) > 6 else None; e = os.environ.get; nbk = int(e("NBK", 2))
    if e("SOLVER") == "gpu": import cdmft_gpu as cg; imp = cg.Impurity(8 * nbk); imp.ckpt = out[:-5] + ".ckpt"   # 24 bath orbitals on the card, continues from the .ckpt of an interrupted run
    else: imp = ck.Impurity(8 * nbk)
    if e("SOLVER") == "gpu" and os.path.exists(imp.ckpt): st = json.load(open(imp.ckpt)); print("continued from the checkpoint", flush=True)
    r, Sf, imp = c.run(tp, tpp, x, U, nbk, float(e("WC", 2.)), it=int(e("ITER", 40)), mix=float(e("MIX", .6)), start=st and ck.extend(st["p"], nbk), mu=st and st["mu"], fixmu=bool(int(e("FIXMU", 0))), log=lambda s: print(s, flush=True), imp=imp)
    r["solution"] = dict(E0=float(imp.E0), cf=[[K, nm, sg, float(v[0]), np.asarray(v[1]).tolist(), np.asarray(v[2]).tolist()] for (K, nm, sg), v in imp.cf.items()]); json.dump(r, open(out, "w")); report(out)
