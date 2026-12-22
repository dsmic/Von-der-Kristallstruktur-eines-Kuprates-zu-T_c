"""Figures for notes/tutorial_dwelle.md. (1) dwelle_sprung.png: how T_c is read off, for the measured stiffness 0.046 t and gap 39 meV: stiffness against temperature
with broken pairs only and with vortices (jump to 0 at 2T/pi), and stiffness against the size of the vortex pairs just below / above T_c. (2) dwelle.png: the same for
three gaps, with the block-phase Monte Carlo, and T_c against stiffness with the range from gap (30-50 meV) and vortex core energy (x0.6-1.5).
The slow numbers are in code/ref/dwelle_fig.json (delete to recompute, ~5 min; Monte Carlo points from code/ref/dwave_mc.json).
Usage: python code/fig_dwelle.py -> notes/fig/dwelle{,_sprung}.png"""
import os, sys, json
import numpy as np
from concurrent.futures import ProcessPoolExecutor
from scipy.interpolate import CubicSpline
from scipy.optimize import brentq
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from kt_rg_qp import solve, from_stiffness, flow, kappa_xy
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."); CACHE = os.path.join(ROOT, "code", "ref", "dwelle_fig.json")
RHO = [.008, .012, .017, .0211, .028, .036, .046, .0603, .08, .1, .125]; VAR = [(39, 1.), (30, 1.), (50, 1.), (39, .6), (39, 1.5)]; RAT = [.2, .46, .95]
def tc(a): r, g, k = a; return from_stiffness(r, g / 461, kappa_scale=k)["Tc"] * 5350
def vortex(c, n=160):   # bare curve (T, rho_b in units of rho(0); lowest T left out, k grid too coarse there) -> spline, T_c, T grid, stiffness with vortices
    X, Y = np.r_[0, c["x"][1:]], np.r_[1, c["y"][1:]]; f = CubicSpline(X, Y); tk = c["T"] / c["rho0"]; T = tk * (1 - np.linspace(1, 0, n)**2.5)[1:-1]; R = []
    for t in T: l, K, ok = flow(float(f(t)) / t, kappa_xy()); R.append(K[-1] * t if ok else np.nan)
    return f, tk, np.r_[0, T, tk], np.r_[1, R, 2 * tk / np.pi]
def curve(x):
    s = solve(x / 4); T = np.linspace(.006, s["T"] * 1.35, 26); return dict(rho0=s["rho0"], T=s["T"], x=list(T / s["rho0"]), y=[s["band"].rho(round(t, 6)) / s["rho0"] for t in T])
if __name__ == "__main__":
    if not os.path.exists(CACHE):
        with ProcessPoolExecutor(12) as p:
            t = list(p.map(tc, [(r, g, k) for g, k in VAR for r in RHO])); c = list(p.map(curve, RAT))
        mc = json.load(open(os.path.join(ROOT, "code", "ref", "dwave_mc.json")))
        json.dump(dict(tc=np.array(t).reshape(len(VAR), -1).tolist(), curves=c, mc=[[r["T"] / r["rho_MF0"], r["rho"] / r["rho_MF0"]] for r in mc]), open(CACHE, "w"))
    D = json.load(open(CACHE)); t = np.array(D["tc"])
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    BLUE, ORANGE, AQUA, VIOLET = "#257de0", "#f47230", "#00b894", "#6a4ce2"; TXT, TXT2, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"
    plt.rcParams.update({"font.size": 10, "axes.edgecolor": TXT2, "axes.labelcolor": TXT, "xtick.color": TXT2, "ytick.color": TXT2, "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 160, "figure.facecolor": "white"})
    fig, (a, b) = plt.subplots(1, 2, figsize=(10.5, 4.1), gridspec_kw={"wspace": .25})
    for c, col, x in zip(D["curves"], (ORANGE, AQUA, BLUE), RAT):
        f, tk, T, R = vortex(c); X = np.linspace(0, max(c["x"]), 200); a.plot(X, f(X), color=col, lw=1.3, ls="--")
        a.plot(np.r_[T, tk], np.r_[R, 0], color=col, lw=2.3, label=f"$\\Delta_0/t_{{\\rm eff}}={x}$"); a.plot(tk, 2 * tk / np.pi, "o", color=col, ms=6, zorder=4)
    d = np.array(D["mc"]); a.plot(d[:, 0], d[:, 1], "D", color=TXT, ms=5, mfc="white", mew=1.4, zorder=5, label="Monte Carlo der Phasen, 0.2")
    x = np.array([0, 1.0]); a.plot(x, 2 * x / np.pi, color=TXT, lw=1.2, ls=":"); a.text(.83, .47, r"$2T/\pi$", color=TXT)
    a.set_xlim(0, 1.0); a.set_ylim(0, 1.03); a.set_xlabel(r"$T\,/\,\rho(0)$"); a.set_ylabel(r"$\rho(T)\,/\,\rho(0)$"); a.grid(axis="y", color=GRID, lw=.7); a.legend(frameon=False, fontsize=9, loc="upper right", bbox_to_anchor=(1.03, 1.04))
    R = np.r_[0, RHO]; z = np.zeros((len(VAR), 1)); t = np.c_[z, t]; b.fill_between(R, t.min(0), t.max(0), color=BLUE, alpha=.16, lw=0); b.plot(R, t[0], color=TXT, lw=1.8)
    f = lambda r: np.interp(r, R, t[0])
    for r, lab, dx, dy in ((.0211, "Streifen + Paarung", .003, -14), (.0603, "homogen gepaart", .003, -14)): b.plot(r, f(r), "o", ms=9, color=BLUE, zorder=4); b.text(r + dx, f(r) + dy, lab, fontsize=9.5, color=TXT, va="center")
    b.errorbar([.036, .046], [74, 97], xerr=[[.0025, .005]] * 2, fmt="D", ms=8, color=ORANGE, lw=1.6, zorder=5); b.text(.053, 84, "Hg1201, gemessen", fontsize=9.5, color=TXT, va="center")
    b.set_xlim(0, .125); b.set_ylim(0, 215); b.set_xlabel(r"Steifigkeit $\rho/t$"); b.set_ylabel("$T_c$ (K)"); b.grid(axis="y", color=GRID, lw=.7)
    fig.savefig(os.path.join(ROOT, "notes", "fig", "dwelle.png"), bbox_inches="tight")

    # ---- how T_c is read off: rho(0) = 0.046 t = 246 K, gap 39 meV (curve 0.46)
    c = D["curves"][1]; f, tk, T, R = vortex(c); K0 = .046 * 5350; g = np.linspace(0, .75, 300); bare = f(g); g2 = 2 * g / np.pi; tq = brentq(lambda x: float(f(x)) - 2 * x / np.pi, .3, .62); w = g <= max(c["x"])
    fig, (a, b) = plt.subplots(1, 2, figsize=(10.8, 4.2), gridspec_kw={"wspace": .27, "width_ratios": [1.2, 1]})
    a.plot(g[w] * K0, bare[w], color=AQUA, lw=1.8, ls="--"); a.plot(np.r_[T, tk, .75] * K0, np.r_[R, 0, 0], color=BLUE, lw=2.6, zorder=3); a.plot(g * K0, g2, color=TXT, lw=1.2, ls=":")
    a.plot(tk * K0, 2 * tk / np.pi, "o", color=BLUE, ms=8, mec="white", mew=1.2, zorder=5); a.plot(tq * K0, 2 * tq / np.pi, "o", color="white", ms=7, mec=AQUA, mew=1.8, zorder=5)
    a.text(107, .60, "nur aufgebrochene Paare", color=TXT, fontsize=9.5); a.text(52, .56, "mit\nWirbeln", color=TXT, fontsize=9.5, ha="center"); a.annotate("", xy=(101, .515), xytext=(66, .575), arrowprops=dict(arrowstyle="-", color=TXT2, lw=.8))
    a.text(14, .115, "$2T/\\pi$", color=TXT, fontsize=10.5); a.text(tk * K0 + 4, .13, f"Sprung auf null:\n$T_c={tk * K0:.0f}$ K", color=TXT, fontsize=9.5, va="center"); a.text(tq * K0, .27, f"ohne Wirbel\nwären es {tq * K0:.0f} K", color=TXT2, fontsize=9.5, va="center", ha="center")
    a.set_xlim(0, 180); a.set_ylim(0, 1.04); a.set_xlabel("Temperatur (K)"); a.set_ylabel(r"Steifigkeit $\rho(T)\,/\,\rho(0)$"); a.grid(axis="y", color=GRID, lw=.7)
    for q, col, lab, xy in ((.97, BLUE, "3 % unter $T_c$: bleibt stehen", (12, .435)), (1.03, ORANGE, "3 % über $T_c$:\nfällt auf null", (42, .13))):
        l, K, ok = flow(float(f(q * tk)) / (q * tk), kappa_xy(), 12); y = K * q * tk; r = np.exp(l); print(f"{q}: start {y[0]:.3f} end {y[-1]:.3f} at r/r0 {r[-1]:.1f}, order {ok}")
        if not ok: r, y = np.r_[r, r[-1] * 1.02], np.r_[y, 0]
        b.plot(r, y, color=col, lw=2.4); b.text(*xy, lab, color=TXT, fontsize=9.5, va="center")
    b.set_xscale("log"); b.set_xlim(1, 3000); b.set_ylim(0, .6); b.set_xticks([1, 10, 100, 1000]); b.set_xticklabels(["1", "10", "100", "1000"]); b.minorticks_off()
    b.set_xlabel("Größe der Wirbelpaare (Wirbelkern = 1)"); b.set_ylabel(r"Steifigkeit $\,/\,\rho(0)$"); b.grid(axis="y", color=GRID, lw=.7)
    fig.savefig(os.path.join(ROOT, "notes", "fig", "dwelle_sprung.png"), bbox_inches="tight"); print("T_c", tk * K0, "without vortices", tq * K0, "bare at T_c", f(tk), "2T/pi", 2 * tk / np.pi)
