"""Figure for notes/tutorial_dwelle.md: (left) quasiparticle-reduced stiffness and transition for three gaps, with the block-phase Monte Carlo (data/dwmc);
(right) T_c against stiffness with the range from gap (30-50 meV) and vortex core energy (x0.6-1.5). Results cached in data/dwelle_fig.json (delete to recompute, ~5 min).
Usage: python code/fig_dwelle.py -> notes/fig/dwelle.png"""
import os, sys, json, glob
import numpy as np
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from kt_rg_qp import solve, from_stiffness
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."); CACHE = os.path.join(ROOT, "data", "dwelle_fig.json")
RHO = [.008, .012, .017, .0211, .028, .036, .046, .0603, .08, .1, .125]; VAR = [(39, 1.), (30, 1.), (50, 1.), (39, .6), (39, 1.5)]; RAT = [.2, .46, .95]
def tc(a): r, g, k = a; return from_stiffness(r, g / 461, kappa_scale=k)["Tc"] * 5350
def curve(x):
    s = solve(x / 4); T = np.linspace(.006, s["T"] * 1.35, 26); return dict(rho0=s["rho0"], T=s["T"], x=list(T / s["rho0"]), y=[s["band"].rho(round(t, 6)) / s["rho0"] for t in T])
if __name__ == "__main__":
    if not os.path.exists(CACHE):
        with ProcessPoolExecutor(12) as p:
            t = list(p.map(tc, [(r, g, k) for g, k in VAR for r in RHO])); c = list(p.map(curve, RAT))
        json.dump(dict(tc=np.array(t).reshape(len(VAR), -1).tolist(), curves=c), open(CACHE, "w"))
    D = json.load(open(CACHE)); t = np.array(D["tc"])
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    BLUE, ORANGE, AQUA, VIOLET = "#257de0", "#f47230", "#00b894", "#6a4ce2"; TXT, TXT2, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"
    plt.rcParams.update({"font.size": 10, "axes.edgecolor": TXT2, "axes.labelcolor": TXT, "xtick.color": TXT2, "ytick.color": TXT2, "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 160, "figure.facecolor": "white"})
    fig, (a, b) = plt.subplots(1, 2, figsize=(10.5, 4.1), gridspec_kw={"wspace": .25})
    for c, col, x in zip(D["curves"], (ORANGE, AQUA, BLUE), RAT):
        X, Y = np.array(c["x"]), np.array(c["y"]); tk = c["T"] / c["rho0"]; m = X <= tk; yk = np.interp(tk, X, Y)
        a.plot(np.r_[0, X[m], tk], np.r_[1, Y[m], yk], color=col, lw=2.2, label=f"$\\Delta_0/t_{{eff}}={x}$"); a.plot(np.r_[tk, X[~m]], np.r_[yk, Y[~m]], color=col, lw=1, ls=":"); a.plot([tk, tk], [0, yk], color=col, lw=1.2, ls="--"); a.plot(tk, yk, "o", color=col, ms=6)
    d = sorted([json.load(open(f)) for f in glob.glob(os.path.join(ROOT, "data/dwmc/bm48b4_T*.json"))], key=lambda r: r["T"])
    a.plot([r["T"] / r["rho_MF0"] for r in d], [r["rho"] / r["rho_MF0"] for r in d], "D", color=VIOLET, ms=5, mfc="white", mew=1.5, label="Monte Carlo der Phasen, 0.2")
    x = np.array([0, 1.0]); a.plot(x, 2 * x / np.pi, color=TXT, lw=1.2, ls="--"); a.text(.83, .47, r"$2T/\pi$", color=TXT)
    a.set_xlim(0, 1.0); a.set_ylim(0, 1.03); a.set_xlabel(r"$T\,/\,\rho(0)$"); a.set_ylabel(r"$\rho(T)\,/\,\rho(0)$"); a.grid(axis="y", color=GRID, lw=.7); a.legend(frameon=False, fontsize=9, loc="upper right", bbox_to_anchor=(1.03, 1.04))
    R = np.r_[0, RHO]; z = np.zeros((len(VAR), 1)); t = np.c_[z, t]; b.fill_between(R, t.min(0), t.max(0), color=BLUE, alpha=.16, lw=0); b.plot(R, t[0], color=TXT, lw=1.8)
    f = lambda r: np.interp(r, R, t[0])
    for r, lab, dx, dy in ((.0211, "Streifen + Paarung", .003, -14), (.0603, "homogen gepaart", .003, -14)): b.plot(r, f(r), "o", ms=9, color=BLUE, zorder=4); b.text(r + dx, f(r) + dy, lab, fontsize=9.5, color=TXT, va="center")
    b.errorbar([.036, .046], [74, 97], xerr=[[.0025, .005]] * 2, fmt="D", ms=8, color=ORANGE, lw=1.6, zorder=5); b.text(.053, 84, "Hg1201, gemessen", fontsize=9.5, color=TXT, va="center")
    b.set_xlim(0, .125); b.set_ylim(0, 215); b.set_xlabel(r"Steifigkeit $\rho/t$"); b.set_ylabel("$T_c$ (K)"); b.grid(axis="y", color=GRID, lw=.7)
    fig.savefig(os.path.join(ROOT, "notes", "fig", "dwelle.png"), bbox_inches="tight")
