"""Figure for notes/tutorial_steifigkeit.md: uniform and transverse stiffness against the wavelength of the field (mean field, tut_steifigkeit.py), visible
fraction with DQMC (s wave, code/ref/dqmc_n050.json) and VAFQMC (Xu point) points. Usage: python code/fig_steifigkeit.py -> notes/fig/steifigkeit_q.png"""
import os, sys, json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bdg_rhoT_q import kt, mu_for
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
BLUE, ORANGE, AQUA, VIOLET = "#257de0", "#f47230", "#00b894", "#6a4ce2"; TXT, TXT2, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": TXT2, "axes.labelcolor": TXT, "xtick.color": TXT2, "ytick.color": TXT2,
                     "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 160, "figure.facecolor": "white"})
L, ts, tp, n = 960, (.3, .2), -.2, .875; ms = [120, 96, 80, 60, 48, 40, 30, 24, 16, 12, 8, 5, 4]; lam = np.array([L / m for m in ms])
fig, (a, b) = plt.subplots(1, 2, figsize=(10.5, 4.0), gridspec_kw={"wspace": .26})
for D0, c, lab in ((1e-6, ORANGE, "Metall"), (.059, BLUE, "Supraleiter, größte Lücke 0.24 $t$"), (.2, AQUA, "Supraleiter, größte Lücke 0.8 $t$")):
    mu = mu_for(n, L, ts, tp, D0); r = np.array([[kt(L, ts, tp, mu, D0, s * m)[:2] for s in (1, -1)] for m in ms]).mean(1) / 4
    a.plot(lam, r[:, 1], color=c, lw=2, label=lab); a.plot([240, 330], [r[0, 0]] * 2, color=c, lw=2, ls="--")
    if D0 > .01: b.plot(lam, r[:, 1] / r[:, 0], color=c, lw=2, label=lab)
a.text(205, .203, "gleichförmig: alle gleich", fontsize=9.5, color=TXT, ha="right"); a.annotate("", xy=(244, .194), xytext=(208, .204), arrowprops=dict(arrowstyle="->", color=TXT2, lw=1))
a.set_xscale("log"); a.set_xticks([8, 12, 24, 48, 96, 240]); a.set_xticklabels([8, 12, 24, 48, 96, 240]); a.minorticks_off(); a.set_xlim(7.5, 340); a.set_ylim(-.02, .22)
a.set_xlabel("Wellenlänge des Feldes (Gitterplätze)"); a.set_ylabel(r"transversale Steifigkeit $\rho_T/t$"); a.grid(axis="y", color=GRID, lw=.7); a.legend(frameon=False, fontsize=9, loc="lower right", bbox_to_anchor=(1.0, .13))
rs = sorted([r for r in json.load(open(os.path.join(ROOT, "code", "ref", "dqmc_n050.json"))) if abs(r["T"] - .1) < 1e-3], key=lambda r: r["L"])
y = np.array([r["rho_s"] / r["rho_s0"] for r in rs]); e = y * np.array([np.hypot(r["drho_s"] / r["rho_s"], r["drho_s0"] / r["rho_s0"]) for r in rs])
b.errorbar([r["L"] for r in rs], y, e, fmt="s", color=VIOLET, ms=6, lw=1.6, label="DQMC, s-Welle")
b.errorbar([12, 23.4, 25.2], [.24, .42, .40], [.03, .03, .04], fmt="D", color=TXT, ms=8, lw=1.8, zorder=5, label="VAFQMC, Xu-Punkt")
b.set_xscale("log"); b.set_xticks([8, 12, 24, 48, 96, 240]); b.set_xticklabels([8, 12, 24, 48, 96, 240]); b.minorticks_off(); b.set_xlim(7.5, 260); b.set_ylim(0, 1.05)
b.set_xlabel("Wellenlänge des Feldes (Gitterplätze)"); b.set_ylabel("sichtbarer Anteil"); b.grid(axis="y", color=GRID, lw=.7); b.text(12.8, .175, "12×12", fontsize=9, color=TXT2); b.text(26.5, .345, "24×6, 24×8", fontsize=9, color=TXT2); b.legend(frameon=False, fontsize=9, loc="lower right", bbox_to_anchor=(1.02, -.02), handlelength=1.4)
fig.savefig(os.path.join(ROOT, "notes", "fig", "steifigkeit_q.png"), bbox_inches="tight")
