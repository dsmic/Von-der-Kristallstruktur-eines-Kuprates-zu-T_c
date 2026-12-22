"""Figures for notes/weg_hg1201_tc.md: (1) the chain with its links and tutorials, (2) T_c against stiffness: effective d-wave model (kt_rg_qp.py with the measured
gap 39 meV), our states, measured Hg1201. Usage: python code/fig_kette.py -> notes/fig/kette_*.png"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "notes", "fig")
BLUE, ORANGE, AQUA, VIOLET = "#257de0", "#f47230", "#00b894", "#6a4ce2"; TXT, TXT2, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": TXT2, "axes.labelcolor": TXT, "xtick.color": TXT2, "ytick.color": TXT2,
                     "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 160, "figure.facecolor": "white"})
fig, ax = plt.subplots(figsize=(10.5, 2.7)); ax.set_xlim(0, 21); ax.set_ylim(0, 5.4); ax.axis("off")
def box(x, w, txt, fc, ec, fs=10):
    ax.add_patch(FancyBboxPatch((x, 2.3), w, 1.9, boxstyle="round,pad=0.02,rounding_size=0.15", fc=fc, ec=ec, lw=1.3)); ax.text(x + w / 2, 3.25, txt, ha="center", va="center", fontsize=fs, color=TXT)
box(.1, 3.2, "Kristall-\nstruktur", "#f4f4f4", TXT2); box(5.9, 3.2, "Hubbard-Modell\n$t,\\ t',\\ t'',\\ U$", "#eef4fd", BLUE); box(11.7, 3.2, "Steifigkeit\n$\\rho_s(0)$", "#e6f7f2", AQUA); box(17.6, 3.2, "Übergangs-\ntemperatur $T_c$", "#fdeee6", ORANGE)
for x0, x1, a, b in ((3.4, 5.8, "DFT, Wannier,\ncRPA", "tutorial_struktur"), (9.2, 11.6, "VAFQMC,\nNQS", "tutorial_vafqmc\ntutorial_nqs"), (15.0, 17.5, "Faktor $c$:\nDQMC u. a.", "tutorial_dqmc\ntutorial_dwelle")):
    ax.annotate("", xy=(x1, 3.25), xytext=(x0, 3.25), arrowprops=dict(arrowstyle="-|>", color=TXT2, lw=1.6))
    ax.text((x0 + x1) / 2, 3.55, a, ha="center", va="bottom", fontsize=8.8, color=TXT); ax.text((x0 + x1) / 2, 2.95, b, ha="center", va="top", fontsize=7.4, color=TXT2)
fig.savefig(os.path.join(OUT, "kette_schema.png"), bbox_inches="tight"); plt.close(fig)

R = np.array([0, .01, .015, .021, .03, .036, .046, .061, .08, .1, .12, .135]); C = np.array([.893] + [.72, .668, .611, .546, .508, .458, .405, .352, .312, .283, .266])   # c_d(rho) from kt_rg_qp.py --Db (39/461)/(rho/0.254)/4
T = C * R * 5350; f = lambda r: np.interp(r, R, T)
fig, a = plt.subplots(figsize=(8.2, 4.6))
a.plot(R, T, color=TXT, lw=1.8, zorder=2); a.text(.088, 172, "d-Welle, effektives Modell", fontsize=9.5, color=TXT, ha="center", va="bottom", rotation=11.5)
x = np.array([0, .05]); a.plot(x, .9 * x * 5350, color=TXT2, lw=1.2, ls=":"); a.text(.0405, 219, "s-Welle\n($c=0.9$)", fontsize=9, color=TXT2, ha="right")
for r, lab, c, dx, dy, ha in ((.021, "Streifen + Paarung (Xu-Punkt)", BLUE, .0025, -17, "left"), (.061, "homogen gepaart\n(Xu-Punkt)", BLUE, .0025, -17, "left"), (.12, "homogen,\nHg-Parameter", VIOLET, 0, -22, "center")):
    a.plot(r, f(r), "o", ms=10, color=c, zorder=4); a.text(r + dx, f(r) + dy, lab, fontsize=9.5, ha=ha, va="center", color=TXT)
a.errorbar([.036, .046], [74, 97], xerr=[[.0025, .005], [.0025, .005]], fmt="D", ms=9, color=ORANGE, zorder=5, capsize=0, lw=1.6)
a.text(.0395, 70, "Hg1201 gemessen, unterdotiert", fontsize=9.5, va="center", color=TXT); a.text(.052, 93, "Hg1201 gemessen, optimal", fontsize=9.5, va="center", color=TXT)
a.set_xlim(0, .138); a.set_ylim(0, 250); a.set_xlabel(r"Steifigkeit $\rho/t$"); a.set_ylabel("$T_c$ (K)"); a.grid(axis="y", color=GRID, lw=.7)
fig.savefig(os.path.join(OUT, "kette_ergebnis.png"), bbox_inches="tight"); plt.close(fig)
