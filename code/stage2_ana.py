"""Stage 2 analysis: rho_s(T, L) and P_s(beta, L) at U=-4, n=0.5.

Two helicity-modulus estimators (see code/smoqy_read.py):
  rho_s0 = (<-k_x> - Lambda_xx(q=0)) / 4          uniform twist on the torus
  rho_s  = (Lambda_xx(qmin,0) - Lambda_xx(0,qmin)) / 4   transverse limit at q_min = 2 pi / L
Literature: Fontenele et al. 2022 Tab. I: T_c = 0.133(2); Paiva et al. 2004: 0.14(2) (HM), beta_c = 7.5(25) (PRG).

Writes data/stage2/summary.jsonl and data/stage2/stage2.png.
Usage: python code/stage2_ana.py [datadir]
"""
import glob
import json
import os
import re
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from smoqy_read import observables  # noqa: E402

datadir = sys.argv[1] if len(sys.argv) > 1 else "data/stage2"
rows = []
for f in sorted(glob.glob(os.path.join(datadir, "ahm_*"))):
    if not glob.glob(os.path.join(f, "global_stats*.csv")):
        continue  # not finished
    m = re.search(r"U(-?[\d.]+)_n([\d.]+)_L(\d+)x\d+_b([\d.]+)_dt([\d.]+)", f)
    U, n_t, L, b, dt = float(m[1]), float(m[2]), int(m[3]), float(m[4]), float(m[5])
    o = observables(f)
    r = dict(U=U, n_target=n_t, L=L, beta=b, T=1 / b, dtau=dt, folder=f)
    for k, (v, e) in o.items():
        r[k], r["d" + k] = float(v), float(e)
    r["Ps_L74"] = r["Ps"] * L ** (-7 / 4)
    r["dPs_L74"] = r["dPs"] * L ** (-7 / 4)
    rows.append(r)

with open(os.path.join(datadir, "summary.jsonl"), "w") as fo:
    for r in rows:
        fo.write(json.dumps(r) + "\n")


def crossing(rs, key):
    """T where rho(T) = 2T/pi, linear interpolation; rough error from the two bracketing points."""
    T = np.array([r["T"] for r in rs])
    g = np.array([r[key] - 2 * r["T"] / np.pi for r in rs])
    dg = np.array([r["d" + key] for r in rs])
    out = []
    for i in range(len(T) - 1):
        if g[i] > 0 >= g[i + 1]:
            slope = (g[i] - g[i + 1]) / (T[i + 1] - T[i])
            out.append((T[i] + g[i] / slope, np.hypot(dg[i], dg[i + 1]) / np.sqrt(2) / slope))
    return out


Ls = sorted({r["L"] for r in rows})
print(f"{'L':>3} {'T':>7} {'n':>7} {'rho_s0':>8} {'err':>7} {'rho_qmin':>8} {'err':>7} {'2T/pi':>7} {'Ps L^-7/4':>9}")
cross = {}
for L in Ls:
    rs = sorted([r for r in rows if r["L"] == L], key=lambda r: r["T"])
    for r in rs:
        print(f"{L:3d} {r['T']:7.4f} {r['n']:7.4f} {r['rho_s0']:8.4f} {r['drho_s0']:7.4f} "
              f"{r['rho_s']:8.4f} {r['drho_s']:7.4f} {2 * r['T'] / np.pi:7.4f} {r['Ps_L74']:9.4f}")
    cross[L] = {k: crossing(rs, k) for k in ("rho_s0", "rho_s")}
for L in Ls:
    for k, lab in (("rho_s0", "q=0   "), ("rho_s", "q_min ")):
        for Tc, dTc in cross[L][k]:
            print(f"L={L:2d} {lab}: rho = 2T/pi at T = {Tc:.4f} +- {dTc:.4f}")
json.dump({str(L): {k: v for k, v in c.items()} for L, c in cross.items()},
          open(os.path.join(datadir, "crossings.json"), "w"), indent=1)

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    col = {8: "#2a78d6", 10: "#eb6834", 12: "#1baf7a", 14: "#eda100", 16: "#e87ba4"}
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.3))
    for L in Ls:
        rs = sorted([r for r in rows if r["L"] == L], key=lambda r: r["T"])
        T = [r["T"] for r in rs]
        ax[0].errorbar(T, [r["rho_s0"] for r in rs], [r["drho_s0"] for r in rs], color=col.get(L),
                       marker="o", ms=5, lw=2, capsize=2, label=f"L={L}, q=0")
        ax[0].errorbar(T, [r["rho_s"] for r in rs], [r["drho_s"] for r in rs], color=col.get(L),
                       marker="o", ms=5, mfc="white", lw=1.2, ls="--", capsize=2, label=f"L={L}, $q_{{min}}$")
        rb = sorted(rs, key=lambda r: r["beta"])
        ax[1].errorbar([r["beta"] for r in rb], [r["Ps_L74"] for r in rb], [r["dPs_L74"] for r in rb],
                       color=col.get(L), marker="o", ms=5, lw=2, capsize=2, label=f"L={L}")
    Tg = np.linspace(0.09, 0.22, 50)
    ax[0].plot(Tg, 2 * Tg / np.pi, color="0.2", lw=1, label=r"$2T/\pi$")
    ax[0].axvspan(0.131, 0.135, color="0.88", zorder=0, label="Fontenele 2022: 0.133(2)")
    ax[0].set_xlabel("T/t"); ax[0].set_ylabel(r"$\rho_s$")
    ax[0].set_title(r"U=-4, n=0.5: helicity modulus (filled: q=0, open: $q_{min}$)", fontsize=10)
    ax[0].legend(fontsize=7, ncol=2, frameon=False)
    ax[1].axvline(7.5, color="0.6", ls="--", lw=1, label=r"Paiva 2004: $\beta_c=7.5(25)$")
    ax[1].set_xlabel(r"$\beta t$"); ax[1].set_ylabel(r"$P_s L^{-7/4}$")
    ax[1].set_title("pair structure factor", fontsize=10); ax[1].legend(fontsize=8, frameon=False)
    for a in ax:
        a.grid(color="0.92", lw=0.6); a.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(os.path.join(datadir, "stage2.png"), dpi=130)
    print("figure:", os.path.join(datadir, "stage2.png"))
except ImportError:
    print("matplotlib not available, no figure")
