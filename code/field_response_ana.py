"""Evaluation of field_response.py: rho of the best response in nested sets of directions, g from one part of the blocks and energy from the other (cross validation).
Usage: python field_response_ana.py out.npz [out2.npz ...]"""
import sys
import numpy as np
def solve(H, b, eps=1e-3):   # ridge in units where every direction has unit curvature
    d = np.sqrt(np.maximum(np.diag(H), 1e-12 * np.abs(np.diag(H)).max() + 1e-300)); return np.linalg.solve(H / np.outer(d, d) + eps * np.eye(len(b)), b / d) / d
def ev(f, nblk=16):
    D = np.load(f); nm = [str(x) for x in D["names"]]; N = int(D["N"]); m = len(D["s"]) // nblk * nblk; bl = lambda k: D[k][:m].reshape(nblk, m // nblk, *D[k].shape[1:]).mean(1); B = {k: bl(k) for k in ("s", "E", "K", "b", "H", "Q")}
    def get(w):
        s = w @ B["s"]; E = w @ B["E"] / s; q = lambda k: np.tensordot(w, B[k], 1) / s; H = q("H") - (E - float(D["Er"])) * q("Q"); return E, q("K"), q("b"), (H + H.T) / 2
    one = np.ones(nblk); jk = lambda F: (F(one), np.sqrt((nblk - 1) / nblk * sum((F(one - np.eye(nblk)[i]) - np.mean([F(one - np.eye(nblk)[j]) for j in range(nblk)], 0)) ** 2 for i in range(nblk))))
    pr = lambda t, v: print(f"  {t:46s} {v[0]:.4f} +- {v[1]:.4f}"); gP = D["gP"]; print(f); pr("E", jk(lambda w: get(w)[0])); pr("rigid K/4N", jk(lambda w: get(w)[1] / (4 * N)))
    pr("rho_a (state follows the Peierls phase)", jk(lambda w: (get(w)[1] + get(w)[2] @ gP) / (4 * N))); pr("energy curvature along the same direction", jk(lambda w: (get(w)[1] + 2 * get(w)[2] @ gP + gP @ get(w)[3] @ gP) / (4 * N)))
    ops = sorted({x.split(":")[1] for x in nm if x[0] == "T"}); ly = lambda o: np.array([gP[nm.index("T0:nn")] * 0 + (x[0] == "T" and x.endswith(":" + o)) for x in nm], float); isF = np.array([x[0] == "F" for x in nm]); isp = np.array([x == "phi" and D["H"].mean(0)[i, i] > 1e-4 * np.diag(D["H"].mean(0)).max() for i, x in enumerate(nm)]); I = np.eye(len(nm))
    sets = [("one common factor", gP[None]), ("one factor per hopping type", np.stack([ly(o) for o in ("nn", "dg")] + ([I[isp][0]] if isp.any() else []))), ("+ k2, sd", np.stack([ly(o) for o in ops] + ([I[isp][0]] if isp.any() else []))),
            ("every step separately", I[~isF & (isp | np.array([x != "phi" for x in nm]))]), ("field phases only (+ common factor)", np.concatenate([gP[None], I[isF]])), ("everything", I[isp | np.array([x != "phi" for x in nm])])]
    for t, S in sets:
        def cv(w, full=False):   # average over 4 splits of the blocks
            out = []
            for r in range(4):
                a = np.isin(np.arange(nblk) % 4, (r, (r + 1) % 4)); E1, K1, b1, H1 = get(w * a); E2, K2, b2, H2 = get(w * ~a); g = -S.T @ solve(S @ H1 @ S.T, S @ b1)
                out.append((K2 + 2 * b2 @ g + g @ H2 @ g) / (4 * N))
            return np.mean(out)
        def al(w): E, K, b, H = get(w); return (K - (S @ b) @ solve(S @ H @ S.T, S @ b)) / (4 * N)
        E, K, b, H = get(one); h = S @ H @ S.T; d_ = np.sqrt(np.abs(np.diag(h))) + 1e-300; w_ = np.linalg.eigvalsh(h / np.outer(d_, d_)); v = jk(cv); u = jk(al); print(f"  best response, {t:36s} ({len(S):2d}) {v[0]:.4f} +- {v[1]:.4f}   (same samples {u[0]:.4f} +- {u[1]:.4f}, smallest eigenvalue {w_[0] / w_[-1]:.1e})")
        if len(S) <= 5: g = -solve(S @ H @ S.T, S @ b); print("      factors " + " ".join(f"{x:.2f}" for x in g))
if __name__ == "__main__":
    for f in sys.argv[1:]: ev(f)
