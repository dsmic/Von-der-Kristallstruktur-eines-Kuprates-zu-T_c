"""Joint evaluation of --rho_fac runs (vafqmc_par.py): pools x and y (equal by symmetry on square clusters) and all given runs, jackknife over the 32 chain blocks of every run.
Usage: python fac_ana.py run1.json [run2.json ...]"""
import sys, json
import numpy as np
def load(f):
    r = json.load(open(f)); return [np.array(r[k]["blocks"]) for k in ("fac_x", "fac_y") if k in r], r
MU = 1.7   # dE/dN for the unprojected Nambu runs (H - mu N is stationary, vafqmc_nambu.make_rho_factor_n)
def g(S, nf):   # sums w, X, D, Y1, Y2, E[, YN, N[, J, l', E1, N1 (general twist)]] -> rigid, rho_a, energy curvature, best factor rho, factor
    X, K, Y1, Y2, E, *q = S[1:] / S[0]; YN, N, J, l, E1, N1 = [*q, 0., 0., 0., 0., 0., 0.][:6]; b = X - K - J * l; H = Y1 - MU * YN - (E - MU * N) * Y2 - 2 * l * (E1 - E * l - MU * (N1 - N * l)); return np.array([K / nf, (K + b) / nf, (K + 2 * b + H) / nf, (K - b * b / H) / nf, -b / H])
def pool(files):
    global MU; B, nf = [], None
    for f in files:
        b, r = load(f); MU = r.get("mu_e", 1.7); nf = 4 * r["Lx"] * r["Ly"]; B.append(sum(b))   # x and y of the same samples stay in one block
    B = np.concatenate(B); T = B.sum(0); v = g(T, nf); j = np.array([g(T - t, nf) for t in B]); m = len(B); return v, np.sqrt((m - 1) * np.mean((j - j.mean(0)) ** 2, 0)), B, nf
if __name__ == "__main__":
    v, d, B, nf = pool(sys.argv[1:]); print(f"{len(sys.argv) - 1} runs, {len(B)} blocks: rigid {v[0]:.4f}({d[0]:.4f})  rho_a {v[1]:.4f}({d[1]:.4f})  curvature {v[2]:.4f}({d[2]:.4f})  best factor {v[4]:.2f}({d[4]:.2f})  rho {v[3]:.4f}({d[3]:.4f})")
