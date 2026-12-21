"""Stage 2b analysis: rho_s estimators at L = 8..16 near T_c, U=-4, n=0.5.

Folders with equal (L, beta) (independent replicas, different sID) are combined:
  mean over replicas; error = replica spread / sqrt(R) if R >= 4, else the within-run (binning) error.
Within-run errors are reported as well, for comparison.

Estimators (code/smoqy_read.py):
  rho_s0 = (<-k_x> - Lambda_xx(q=0)) / 4                   uniform twist on the torus
  rho_s  = (Lambda_xx(qmin,0) - Lambda_xx(0,qmin)) / 4      transverse limit at q_min = 2 pi / L

Writes data/stage2b/combined.jsonl and data/stage2b/stage2b.png.
Usage: python code/stage2b_ana.py [datadir ...]   (default: data/stage2 data/stage2b)
"""
import glob
import json
import os
import re
import sys
from collections import defaultdict

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from smoqy_read import observables, stability  # noqa: E402

dirs = sys.argv[1:] or ["data/stage2", "data/stage2b"]
KEYS = ["n", "kin_x", "LamL", "LamT", "Lam0", "rho_s", "rho_s0", "Ps"]
groups = defaultdict(list)
stab = defaultdict(list)
for d in dirs:
    for f in sorted(glob.glob(os.path.join(d, "ahm_*"))):
        if not glob.glob(os.path.join(f, "global_stats*.csv")):
            continue
        m = re.search(r"U(-?[\d.]+)_n([\d.]+)_L(\d+)x\d+_b([\d.]+)_dt([\d.]+)", f)
        L_, b_ = int(m[3]), float(m[4])
        groups[(L_, b_)].append(observables(f))
        sid = f.rsplit("-", 1)[-1]
        logs = [os.path.join(d, f"log_L{L_}_b{b_}_s{sid}.txt"), os.path.join(d, f"log_L{L_}_b{b_}.txt")]
        st = stability(f, next((x for x in logs if os.path.exists(x)), None))
        st["folder"] = f
        stab[(L_, b_)].append(st)

print("numerical stability (dG = running max of Green's-function error, threshold 1e-6):")
for key in sorted(stab):
    sts = stab[key]
    worst = max(max(x["dG"], x["dG_log"]) for x in sts)
    nbad = sum(x["flag"] != "ok" for x in sts)
    print(f"  L={key[0]:2d} beta={key[1]:5.2f}: runs={len(sts)} max dG={worst:.1e} "
          f"n_stab_final={sorted({x['n_stab_final'] for x in sts})} flagged={nbad}")
    for x in sts:
        if x["flag"] != "ok":
            print(f"     {x['flag']}: {os.path.basename(x['folder'])} dG={max(x['dG'], x['dG_log']):.2e} warnings={x['n_warn']}")

rows = []
for (L, b), obs in sorted(groups.items()):
    R = len(obs)
    r = dict(L=L, beta=b, T=1 / b, R=R)
    for k in KEYS:
        v = np.array([o[k][0] for o in obs]); e = np.array([o[k][1] for o in obs])
        r[k] = float(v.mean())
        r["d" + k + "_in"] = float(np.sqrt((e ** 2).sum()) / R)
        r["d" + k + "_rep"] = float(v.std(ddof=1) / np.sqrt(R)) if R > 1 else float("nan")
        r["d" + k] = r["d" + k + "_rep"] if R >= 4 else r["d" + k + "_in"]
    rows.append(r)

out = os.path.join(dirs[-1], "combined.jsonl")
with open(out, "w") as fo:
    for r in rows:
        fo.write(json.dumps(r) + "\n")


def crossing(rs, key):
    T = np.array([r["T"] for r in rs]); g = np.array([r[key] - 2 * r["T"] / np.pi for r in rs])
    dg = np.array([r["d" + key] for r in rs]); res = []
    for i in range(len(T) - 1):
        if g[i] > 0 >= g[i + 1]:
            slope = (g[i] - g[i + 1]) / (T[i + 1] - T[i])
            res.append((T[i] + g[i] / slope, np.hypot(dg[i], dg[i + 1]) / np.sqrt(2) / slope))
    return res


Ls = sorted({r["L"] for r in rows})
print(f"{'L':>3} {'T':>7} {'R':>2} {'n':>7} {'rho_s0':>8} {'err_rep':>7} {'err_in':>7} "
      f"{'rho_qmin':>8} {'err_rep':>7} {'err_in':>7} {'diff':>7} {'2T/pi':>7}")
for r in rows:
    if r["T"] < 0.12 or r["T"] > 0.15:
        continue
    print(f"{r['L']:3d} {r['T']:7.4f} {r['R']:2d} {r['n']:7.4f} {r['rho_s0']:8.4f} {r['drho_s0_rep']:7.4f} "
          f"{r['drho_s0_in']:7.4f} {r['rho_s']:8.4f} {r['drho_s_rep']:7.4f} {r['drho_s_in']:7.4f} "
          f"{r['rho_s0'] - r['rho_s']:7.4f} {2 * r['T'] / np.pi:7.4f}")
cross = {}
for L in Ls:
    rs = sorted([r for r in rows if r["L"] == L], key=lambda r: r["T"])
    cross[L] = {k: crossing(rs, k) for k in ("rho_s0", "rho_s")}
    for k, lab in (("rho_s0", "q=0  "), ("rho_s", "q_min")):
        for Tc, dTc in cross[L][k]:
            print(f"L={L:2d} {lab}: T_cross = {Tc:.4f} +- {dTc:.4f}")
json.dump({str(L): c for L, c in cross.items()}, open(os.path.join(dirs[-1], "crossings.json"), "w"), indent=1)

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    col = {8: "#2a78d6", 10: "#eb6834", 12: "#1baf7a", 16: "#e87ba4", 20: "#eda100"}
    fig, ax = plt.subplots(1, 3, figsize=(14, 4.3))
    for L in Ls:
        rs = sorted([r for r in rows if r["L"] == L and 0.11 < r["T"] < 0.16], key=lambda r: r["T"])
        T = [r["T"] for r in rs]
        ax[0].errorbar(T, [r["rho_s0"] for r in rs], [r["drho_s0"] for r in rs], color=col.get(L),
                       marker="o", ms=5, lw=2, capsize=2, label=f"L={L}")
        ax[0].errorbar(T, [r["rho_s"] for r in rs], [r["drho_s"] for r in rs], color=col.get(L),
                       marker="o", ms=5, mfc="white", lw=1.2, ls="--", capsize=2)
        ax[1].errorbar(T, [r["rho_s0"] - r["rho_s"] for r in rs],
                       [np.hypot(r["drho_s0"], r["drho_s"]) for r in rs], color=col.get(L),
                       marker="o", ms=5, lw=2, capsize=2, label=f"L={L}")
    Tg = np.linspace(0.11, 0.16, 20)
    ax[0].plot(Tg, 2 * Tg / np.pi, color="0.2", lw=1, label=r"$2T/\pi$")
    ax[0].axvspan(0.131, 0.135, color="0.88", zorder=0, label="Fontenele 2022")
    ax[0].set_xlabel("T/t"); ax[0].set_ylabel(r"$\rho_s$")
    ax[0].set_title(r"$\rho_s$ (filled: q=0, open: $q_{min}$)", fontsize=10)
    ax[0].legend(fontsize=8, frameon=False)
    ax[1].axhline(0, color="0.5", lw=0.8)
    ax[1].set_xlabel("T/t"); ax[1].set_ylabel(r"$\rho_{s}(q=0)-\rho_{s}(q_{min})$")
    ax[1].set_title("difference of the estimators", fontsize=10); ax[1].legend(fontsize=8, frameon=False)
    for k, mk, lab in (("rho_s0", "o", "q=0"), ("rho_s", "s", r"$q_{min}$")):
        pts = [(L, *cross[L][k][0]) for L in Ls if cross[L][k]]
        if pts:
            x = [1 / p[0] for p in pts]
            ax[2].errorbar(x, [p[1] for p in pts], [p[2] for p in pts], marker=mk, ms=6, lw=1.5,
                           capsize=2, color="#2a78d6" if k == "rho_s0" else "#eb6834", label=lab)
    ax[2].axhspan(0.131, 0.135, color="0.88", zorder=0, label="Fontenele 2022")
    ax[2].set_xlabel("1/L"); ax[2].set_ylabel(r"$T$ where $\rho_s = 2T/\pi$")
    ax[2].set_xlim(left=0); ax[2].set_title("finite-size crossing temperature", fontsize=10)
    ax[2].legend(fontsize=8, frameon=False)
    for a in ax:
        a.grid(color="0.92", lw=0.6); a.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(os.path.join(dirs[-1], "stage2b.png"), dpi=130)
    print("figure:", os.path.join(dirs[-1], "stage2b.png"))
except ImportError:
    print("matplotlib not available, no figure")
