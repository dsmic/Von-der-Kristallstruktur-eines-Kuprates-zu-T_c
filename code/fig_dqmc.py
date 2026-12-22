"""Figures for notes/tutorial_dqmc.md: (1) rho_s(T) at U = -4, n = 0.5 with the KT line, and the transverse estimator relative to the uniform one;
(2) rho_s(T)/rho_s(0) against T/rho_s(0): the KT line crosses at c. s wave: DQMC (data/stage2b, stage3), d wave: block-phase Monte Carlo (data/dwmc).
Usage: python code/fig_dqmc.py -> notes/fig/dqmc_*.png"""
import os, json, glob
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."); OUT = os.path.join(ROOT, "notes", "fig")
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
TXT, TXT2, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"
RAMP = {8: "#a9cbf5", 12: "#4b93e6", 16: "#144f96"}
plt.rcParams.update({"font.size": 10, "axes.edgecolor": TXT2, "axes.labelcolor": TXT, "xtick.color": TXT2, "ytick.color": TXT2,
                     "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 160, "figure.facecolor": "white"})
rs = [json.loads(l) for l in open(os.path.join(ROOT, "data/stage2b/combined.jsonl"))]
fig, (a, b) = plt.subplots(1, 2, figsize=(10.5, 3.9), gridspec_kw={"wspace": .27})
for L in (8, 12, 16):
    s = sorted([r for r in rs if r["L"] == L and r["T"] < .185], key=lambda r: r["T"])
    a.errorbar([r["T"] for r in s], [r["rho_s0"] for r in s], [r["drho_s0"] for r in s], color=RAMP[L], marker="o", ms=5, lw=1.8, label=f"{L}×{L}")
x = np.array([.09, .185]); a.plot(x, 2 * x / np.pi, color=TXT, ls="--", lw=1.2); a.text(.171, .098, r"$2T/\pi$", color=TXT, fontsize=10)
a.set_xlabel("Temperatur $T/t$"); a.set_ylabel(r"Steifigkeit $\rho_s(T)$"); a.legend(frameon=False, loc="lower left"); a.grid(axis="y", color=GRID, lw=.7); a.set_ylim(0, .14)
for T, c, m in ((.1, BLUE, "o"), (.1149, ORANGE, "s")):
    s = sorted([r for r in rs if abs(r["T"] - T) < 1e-3], key=lambda r: r["L"]); y = np.array([r["rho_s"] / r["rho_s0"] for r in s])
    e = y * np.array([np.hypot(r["drho_s"] / r["rho_s"], r["drho_s0"] / r["rho_s0"]) for r in s])
    b.errorbar([r["L"] for r in s], y, e, color=c, marker=m, ms=6, lw=1.8, label=f"$T={T:.3g}$")
b.axhline(1, color=TXT, ls="--", lw=1.2); b.text(8, 1.01, "voll sichtbar", fontsize=9, color=TXT2, va="bottom")
b.set_ylim(.5, 1.08); b.set_xticks([8, 10, 12, 16]); b.set_xlabel(r"Gitterlänge $L$ (kleinstes $q=2\pi/L$)"); b.set_ylabel("transversal / gleichförmig"); b.legend(frameon=False, loc="lower right"); b.grid(axis="y", color=GRID, lw=.7)
fig.savefig(os.path.join(OUT, "dqmc_rho_T.png"), bbox_inches="tight"); plt.close(fig)

fig, a = plt.subplots(figsize=(7.2, 4.2))
s = sorted([r for r in rs if r["L"] == 16], key=lambda r: r["T"]); r0 = .135
a.errorbar([r["T"] / r0 for r in s], [r["rho_s0"] / r0 for r in s], [r["drho_s0"] / r0 for r in s], color=BLUE, marker="o", ms=5, lw=1.8, label="s-Welle, DQMC, $n=1/2$")
s3 = json.load(open(os.path.join(ROOT, "data/stage3/stage3.json"))); s3 = s3 if isinstance(s3, list) else list(s3.values()); r0 = .157
s = sorted([r for r in s3 if r["Lx"] == 16 and r["n"] == .875], key=lambda r: r["T"])
a.errorbar([r["T"] / r0 for r in s], [(r["rho_x"][0] + r["rho_y"][0]) / 2 / r0 for r in s], [np.hypot(r["rho_x"][1], r["rho_y"][1]) / 2 / r0 for r in s], color=AQUA, marker="s", ms=5, lw=1.8, label="s-Welle, DQMC, $n=7/8$")
d = sorted([json.load(open(f)) for f in glob.glob(os.path.join(ROOT, "data/dwmc/bm48b4_T*.json"))], key=lambda r: r["T"]); r0 = d[0]["rho_MF0"]
a.errorbar([0] + [r["T"] / r0 for r in d], [1] + [r["rho"] / r0 for r in d], [0] + [r["drho"] / r0 for r in d], color=ORANGE, marker="D", ms=5, lw=1.8, label="d-Welle, effektives Modell")
x = np.array([0, 1.3]); a.plot(x, 2 * x / np.pi, color=TXT, ls="--", lw=1.2); a.text(1.17, .66, r"$2T/\pi$", color=TXT)
for c, t in ((.296, "$c_d\\approx0.30$"), (.93, "$c\\approx0.9$")):
    a.plot([c, c], [0, 2 * c / np.pi], color=TXT2, lw=1, ls=":"); a.text(c - .012 if c < .5 else c + .012, .03, t, fontsize=10, color=TXT, ha="right" if c < .5 else "left")
a.set_xlim(0, 1.3); a.set_ylim(0, 1.12); a.set_xlabel(r"$T\,/\,\rho_s(0)$"); a.set_ylabel(r"$\rho_s(T)\,/\,\rho_s(0)$"); a.legend(frameon=False, loc="upper right", bbox_to_anchor=(1.0, 1.05)); a.grid(axis="y", color=GRID, lw=.7)
fig.savefig(os.path.join(OUT, "dqmc_faktor_c.png"), bbox_inches="tight"); plt.close(fig)
