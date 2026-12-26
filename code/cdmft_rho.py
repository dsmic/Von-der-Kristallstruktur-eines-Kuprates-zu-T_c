"""Stiffness of a stored cluster DMFT solution (json of cdmft_k.py or cdmft_gpu.py with the entry "solution") without solving the impurity again: k grid refined where it matters (nodes), plus shifted grids for comparison.
Usage: python cdmft_rho.py result.json ..."""
import os; os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")   # one thread per process
import sys, json
from concurrent.futures import ProcessPoolExecutor
import numpy as np, cdmft as c
TWIST_PAIRS = int(os.environ.get("TWIST_PAIRS", 1))   # 0: only the normal self-energy follows the field
def sigma(r):   # self-energy function (4, nz, 2, 2) of the stored solution
    tp, tpp, mu, nbk = (r[k] for k in ("tp", "tpp", "mu", "nbk")); p = np.array(r["p"]); tc = np.zeros((4, 4)); I = type("S", (), dict(G=c.Impurity.G))()
    for (dx, dy), t in c.HOP(tp, tpp):
        for j, (a, b) in enumerate(c.R):
            if 0 <= a + dx < 2 and 0 <= b + dy < 2: tc[a + dx + 2 * (b + dy), j] += t
    I.cf = {(K, nm, sg): (n, np.array(a), np.array(b)) for K, nm, sg, n, a, b in r["solution"]["cf"]}; I.E0 = r["solution"]["E0"]; hc = np.zeros((8, 8)); hc[:4, :4] = tc - mu * np.eye(4); hc[4:, 4:] = -tc + mu * np.eye(4); hK = c.toK(hc[None])[:, 0]
    return lambda z: z[None, :, None, None] * np.eye(2) - hK[:, None] - c.hyb(p, z, nbk) - np.linalg.inv(I.G(z))
def kmap(Sf, tp, tpp, mu, kx, ky, nw=480, scale=.5):   # contribution of every k point to rho (both signs of kx); the mean over the zone is the stiffness
    w, g = c.mapw(nw, scale); Sig = c.toR(Sf(1j * w)); dx = (c.R[:, None, 0] - c.R[None, :, 0]).astype(float); dS = 0 * Sig; dS[:, :4, :4] = -1j * dx * Sig[:, :4, :4]; dS[:, 4:, 4:] = 1j * dx * Sig[:, 4:, 4:]
    if TWIST_PAIRS: sx = (c.R[:, None, 0] + c.R[None, :, 0]).astype(float); dS[:, :4, 4:] = -1j * sx * Sig[:, :4, 4:]; dS[:, 4:, :4] = 1j * sx * Sig[:, 4:, :4]   # full Nambu matrix, V Sigma V^dag with V_i = exp(-i tau_3 A x_i) (eq. 8 of Wang et al.)
    out = np.zeros(len(kx))
    for s in (1, -1):
        H, V, V2 = (c.hN(s * kx, ky, tp, tpp, mu, 0., d) for d in (0, 1, 2))
        for ww, gg, S, T in zip(w, g, Sig, dS): G = np.linalg.inv(1j * ww * np.eye(8) - H - S); out += gg / np.pi * (np.einsum("kij,kji->k", V2, G) + np.einsum("kij,kji->k", V @ G, (V + T) @ G)).real / 2
    return out / 16
def shifted(Sf, tp, tpp, mu, nk, m=4, **kw):   # m x m shifted grids together = one grid of nk m points per direction, given as the values of the single grids
    v = np.empty((m, m))
    for a in range(m):
        for b in range(m): x, y = ((np.arange(nk) + (q + .5) / m) * np.pi / nk for q in (a, b)); X, Y = np.meshgrid(x, y, indexing="ij"); v[a, b] = kmap(Sf, tp, tpp, mu, X.ravel(), Y.ravel(), **kw).mean()
    return v
def adaptive(r, n=64, levels=9, tol=2e-8, nproc=None):   # cells split into 2 x 2 as long as the sum changes by more than tol: the nodes of the d wave need it (24 bath orbitals: plain grids 24 ... 96 scatter from 0.000 to 0.066)
    q = (r["tp"], r["tpp"], r["mu"]); h = np.pi / n; g = (np.arange(n) + .5) * h; X, Y = (t.ravel() for t in np.meshgrid(g, g, indexing="ij")); A = 1 / n ** 2; tot, out = 0., []
    with ProcessPoolExecutor(nproc, initializer=_init, initargs=(r,)) as ex:
        km = lambda X, Y, nw: np.concatenate(list(ex.map(_task, [(x, y, q, nw) for x, y in zip(np.array_split(X, len(X) // 400 + 1), np.array_split(Y, len(X) // 400 + 1))])))
        v = km(X, Y, 480); out.append(v.mean())
        for lev in range(1, levels + 1):
            XX = np.concatenate([X + s * h / 4 for s in (-1, -1, 1, 1)]); YY = np.concatenate([Y + s * h / 4 for s in (-1, 1, -1, 1)]); w = km(XX, YY, 480 if lev < 5 else 960).reshape(4, -1); h /= 2; m = w.mean(0); bad = abs(m - v) * A > 4 * tol; tot += (m[~bad] * A).sum(); out.append(tot + (m[bad] * A).sum())
            X, Y, v, A = XX.reshape(4, -1)[:, bad].ravel(), YY.reshape(4, -1)[:, bad].ravel(), w[:, bad].ravel(), A / 4
            if not 0 < len(X) < 60000: break
    return np.array(out)
def finite_field(r, A, n=48, levels=9, nproc=None):   # J(A) / (4 A) for a field of finite strength (Wang et al. use A = 0.01): Cooper pairs near the nodes are broken, the stiffness is smaller than for A -> 0
    q = (r["tp"], r["tpp"], r["mu"]); tol = 6.4e-6 * A; h = np.pi / n; g = (np.arange(n) + .5) * h - np.pi / 2; X, Y = (t.ravel() for t in np.meshgrid(g, g, indexing="ij")); a = 1 / n ** 2; tot = 0.
    with ProcessPoolExecutor(nproc, initializer=_init, initargs=(r,)) as ex:
        km = lambda X, Y, nw: np.concatenate(list(ex.map(_current, [(x, y, q, A, nw) for x, y in zip(np.array_split(X, len(X) // 300 + 1), np.array_split(Y, len(X) // 300 + 1))]))); v = km(X, Y, 480)
        for l in range(1, levels + 1):
            XX = np.concatenate([X + s * h / 4 for s in (-1, -1, 1, 1)]); YY = np.concatenate([Y + s * h / 4 for s in (-1, 1, -1, 1)]); u = km(XX, YY, 480 if l < 4 else 960).reshape(4, -1); h /= 2; m = u.mean(0); bad = abs(m - v) * a > tol; tot += (m[~bad] * a).sum()
            now = tot + (m[bad] * a).sum(); X, Y, v, a = XX.reshape(4, -1)[:, bad].ravel(), YY.reshape(4, -1)[:, bad].ravel(), u[:, bad].ravel(), a / 4
            if not 0 < len(X) < 40000: break
    return now / A / 16
def _current(t):   # Tr v G(A) for every k point, the whole self-energy turned with the field
    kx, ky, q, A, nw = t; w, g = c.mapw(nw, .5); S = c.toR(SF(1j * w)); x = c.R[:, 0]; V = np.concatenate([np.exp(-1j * A * x), np.exp(1j * A * x)]); S = V[:, None] * S * V.conj(); H, v = (c.hN(kx, ky, *q, A, m) for m in (0, 1))
    return sum(gg / np.pi * np.einsum("kij,kji->k", v, np.linalg.inv(1j * ww * np.eye(8) - H - s)).real for ww, gg, s in zip(w, g, S))
def _init(r): global SF; SF = sigma(r)
def _task(a): return kmap(SF, *a[2], a[0], a[1], nw=a[3])
if __name__ == "__main__":
    for f in sys.argv[1:]: r = json.load(open(f)); v = adaptive(r); print(f"{f}: doping {r['x']}  rho {v[-1]:.4f}  (refinement levels: {' '.join(f'{x:.4f}' for x in v)})", flush=True)
