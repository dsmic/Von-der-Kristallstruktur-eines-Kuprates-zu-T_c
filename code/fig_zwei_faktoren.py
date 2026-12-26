"""Figure for notes/tutorial_feldfaktor.md, section 11: extension of the springs for one and for two response factors (ideal projection, effective time 0.43) and the exact 4x4 springs (Xu, data/ed/hg44/cur_xu77.txt)."""
import os
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
R = os.path.dirname(os.path.abspath(__file__)); TXT, TXT2, GRID, BLUE, ORANGE = "#1f1f1f", "#6b6b6b", "#e6e6e6", "#257de0", "#d9601a"
plt.rcParams.update({"font.size": 10.5, "axes.edgecolor": TXT2, "axes.labelcolor": TXT, "xtick.color": TXT2, "ytick.color": TXT2, "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 170})
E = np.array([1.05, 2.74, 3.54, 4.85, 7.09, 9.65, 13.23]); l = np.array([.0269, .0146, .0099, .0044, .0093, .0148, .0036]); t = .43
F = lambda D, e: np.array([np.exp(-a * t * D) - np.exp(-b * t * D) for a, b in zip(e[:-1], e[1:])])
def best(e): V = F(E, e); g = np.linalg.solve((V * l) @ V.T, V @ l); return g, l.sum() - (V @ l) @ g
x = np.linspace(.2, 14, 300); fig, a = plt.subplots(figsize=(7.4, 4.3)); a.axhline(1, color=TXT, lw=2)
for e, c, ls, nm in (([0, 1], ORANGE, (0, (5, 3)), "ein Faktor"), ([0, .5, 1], BLUE, "-", "früh + spät")):
    g, err = best(e); a.plot(x, g @ F(x, e), color=c, lw=2, ls=ls, label=f"{nm}: Restfehler von $\\rho$ {err:.3f}"); a.scatter(E, g @ F(E, e), s=2600 * l, color=c, zorder=3, edgecolor="white", linewidth=1); print(nm, "g (late ... early)", g.round(2), "error", round(err, 4), "extension", (g @ F(E, e)).round(2))
a.text(13.9, 1.02, "richtig gedehnt", ha="right", color=TXT); a.set_xlabel("Energie der Feder ($t$): links weich, rechts hart"); a.set_ylabel("Dehnung, gemessen an der richtigen"); a.set_ylim(0, 1.4); a.set_xlim(0, 14); a.grid(color=GRID, lw=.7); a.set_axisbelow(True); a.legend(frameon=False, loc="lower right"); fig.savefig(os.path.join(R, "..", "notes", "fig", "zwei_faktoren.png"), bbox_inches="tight")
