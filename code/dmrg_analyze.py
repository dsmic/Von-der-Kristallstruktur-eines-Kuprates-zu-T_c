"""Analysis of dmrg_cyl.jl output (tag.txt): chi extrapolation of the pair correlations, K_SC and K_CDW.
Usage: python code/dmrg_analyze.py tag.txt [tag2.txt ...] [--chimax 3000] [--rfit 3,14]
1) P_ab(r, chi) at every measured chi; extrapolation linear in 1/chi through the two largest chi (crude; with >= 3 chi
   a weighted linear fit in 1/chi over all of them).
2) K_SC: P_yy(r) ~ r^-K (power law) vs exp(-r/xi), least squares in log P over r in rfit (only P > 0), rms of log residuals.
3) K_CDW: Friedel oscillations of the column density from the open ends (White, Affleck, Scalapino PRB 65, 165122):
   n(x) = n0 + A cos(Q x + phi) / [(L+1)/pi sin(pi (x+1)/(L+1))]^(K_c/2), fitted to the central columns.
"""
import argparse
import re

import numpy as np
from scipy.optimize import curve_fit

p = argparse.ArgumentParser()
p.add_argument("files", nargs="+"); p.add_argument("--chimax", type=int, default=10 ** 9)
p.add_argument("--rfit", default="3,14"); p.add_argument("--edge", type=int, default=2, help="columns dropped at each end (Friedel fit)")
a = p.parse_args()
r0, r1 = map(int, a.rfit.split(","))


def parse(fn):
    data, cur = {}, None
    for line in open(fn):
        if line.startswith("# chi"):
            m = re.match(r"# chi (\d+)\s+E = (\S+)", line); cur = int(m.group(1)); data[cur] = dict(E=float(m.group(2)), P=[])
        elif line.startswith("r="):
            data[cur]["P"].append([float(v) for v in re.findall(r"P_\w+ (\S+)", line)])
        elif line.startswith("density"):
            data[cur]["n"] = np.array([float(v) for v in re.findall(r"[-\d.]+", line.split(":", 1)[1])])
    for d in data.values():
        d["P"] = np.array(d["P"])   # (r, [yy, xx, yx])
    return data


def fit_decay(r, P):
    m = P > 0; r, lp = r[m], np.log(P[m])
    if len(r) < 3:
        return None
    cp = np.polyfit(np.log(r), lp, 1); ce = np.polyfit(r, lp, 1)
    rms = lambda res: float(np.sqrt(np.mean(res ** 2)))
    return dict(K=-cp[0], rms_pow=rms(lp - np.polyval(cp, np.log(r))), xi=-1 / ce[0], rms_exp=rms(lp - np.polyval(ce, r)), n=len(r))


def friedel(n, edge):
    L = len(n); x = np.arange(L); sel = slice(edge, L - edge)
    conf = (L + 1) / np.pi * np.sin(np.pi * (x + 1) / (L + 1))
    f = lambda x, n0, A, Q, ph, K: n0 + A * np.cos(Q * x + ph) / conf[x.astype(int)] ** (K / 2)
    dn = n - n.mean(); k = np.fft.rfftfreq(L) * 2 * np.pi; Q0 = k[1 + np.argmax(np.abs(np.fft.rfft(dn))[1:])]
    best = None
    for ph0 in np.linspace(0, 2 * np.pi, 8, endpoint=False):
        for K0 in (0.5, 1.0, 2.0):
            try:
                pp, cov = curve_fit(f, x[sel].astype(float), n[sel], p0=[n.mean(), 0.05, Q0, ph0, K0], maxfev=20000)
            except RuntimeError:
                continue
            res = float(np.sqrt(np.mean((f(x[sel].astype(float), *pp) - n[sel]) ** 2)))
            if best is None or res < best[2]:
                best = (pp, np.sqrt(np.diag(cov)), res)
    return best


for fn in a.files:
    d = parse(fn); chis = sorted(c for c in d if c <= a.chimax and len(d[c]["P"]))
    print(f"=== {fn}  chi = {chis}  E = {[round(d[c]['E'], 4) for c in chis]}")
    R = np.arange(1, len(d[chis[-1]]["P"]) + 1)
    x = 1.0 / np.array(chis, float)
    if len(chis) >= 2:   # linear in 1/chi
        Pext = np.array([[np.polyval(np.polyfit(x, [d[c]["P"][i, j] for c in chis], 1), 0.0) for j in range(3)] for i in range(len(R))])
    else:
        Pext = None
    print("  r   " + "  ".join(f"P_yy(chi={c})" for c in chis) + "   P_yy(1/chi->0)   P_xx(chi_max)  P_yx(chi_max)")
    for i, r in enumerate(R):
        print(f"  {r:2d}  " + "  ".join(f"{d[c]['P'][i, 0]:+12.3e}" for c in chis)
              + (f"   {Pext[i, 0]:+12.3e}" if Pext is not None else "") + f"   {d[chis[-1]]['P'][i, 1]:+12.3e}  {d[chis[-1]]['P'][i, 2]:+12.3e}")
    m = (R >= r0) & (R <= r1)
    for lab, P in [(f"chi={chis[-1]}", d[chis[-1]]["P"][:, 0])] + ([("1/chi->0", Pext[:, 0])] if Pext is not None else []):
        fd = fit_decay(R[m], P[m])
        if fd:
            print(f"  P_yy decay r={r0}..{r1} ({lab}, {fd['n']} pts>0): power K_SC={fd['K']:.2f} (rms {fd['rms_pow']:.2f})"
                  f" | exp xi={fd['xi']:.2f} (rms {fd['rms_exp']:.2f})")
    for c in chis:
        if "n" in d[c]:
            b = friedel(d[c]["n"], a.edge)
            if b:
                pp, dp, res = b
                print(f"  Friedel chi={c}: Q/2pi={abs(pp[2]) / 2 / np.pi:.4f} (lambda={2 * np.pi / abs(pp[2]):.2f})  A={abs(pp[1]):.3f}"
                      f"  K_CDW={pp[4]:.2f}+-{dp[4]:.2f}  rms {res:.4f}")
