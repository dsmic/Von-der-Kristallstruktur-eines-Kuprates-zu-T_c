"""Figure for notes/tutorial_steifigkeit.md: uniform against transversely modulated vector potential A_x(y) on 12 sites, the magnetic field B = -dA_x/dy it contains
(flux per plaquette), and the stiffness each of them measures for a metal and a d-wave superconductor (mean field, tut_steifigkeit.py; transverse: wavelength 240).
Usage: python code/fig_feld.py -> notes/fig/steifigkeit_feld.png"""
import os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tut_steifigkeit import table
BLUE, ORANGE, TXT, TXT2, GRID = "#257de0", "#f47230", "#1f1f1f", "#6b6b6b", "#e6e6e6"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": TXT2, "axes.labelcolor": TXT, "xtick.color": TXT2, "ytick.color": TXT2,
                     "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 160, "figure.facecolor": "white"})
L = 12; y = np.arange(L); (um, tm), (us, ts) = table(1e-6), table(.059); print("metal", um, tm[-1], "superconductor", us, ts[-1])
fig = plt.figure(figsize=(12, 5.9)); gs = fig.add_gridspec(2, 5, height_ratios=[4.3, 1], width_ratios=[4, 1.1, .9, 4, 1.1], hspace=.3, wspace=.08)
for c, (A, ttl, sub, val) in enumerate(((np.ones(L), "Gleichförmig: überall gleich", "Misst das Drude-Gewicht $D$", (um, us)),
                                        (np.cos(2 * np.pi * (y - 5.5) / L), "Quer gewellt: jede Zeile anders", "Misst (bei langer Welle) die superfluide Steifigkeit $\\rho_s$", (tm[-1], ts[-1])))):
    a = fig.add_subplot(gs[0, 3 * c]); b = fig.add_subplot(gs[0, 3 * c + 1], sharey=a); B = -(np.roll(A, -1) - A)          # flux of the plaquettes between rows y and y+1
    m = 2 * np.sin(np.pi / L)
    for j in range(L - 1): a.axhspan(j, j + 1, color=ORANGE if B[j] > 0 else BLUE, alpha=.34 * abs(B[j]) / m, lw=0, zorder=0)
    for j in range(L):
        a.plot([-.4, L - .6], [j, j], color=GRID, lw=.8, zorder=1)
        for x in range(0, L, 2):
            if abs(A[j]) > .05: a.annotate("", xy=(x + .5 + .85 * A[j], j), xytext=(x + .5 - .85 * A[j], j), arrowprops=dict(arrowstyle="-|>", color=TXT, lw=1.5, shrinkA=0, shrinkB=0, mutation_scale=9), zorder=3)
    a.set_xlim(-.6, L - .4); a.set_ylim(-.5, L - .5); a.set_aspect("equal"); a.set_xticks([]); a.set_yticks([]); [a.spines[k].set_visible(False) for k in ("left", "bottom")]; a.set_title(ttl, fontsize=11, color=TXT, loc="left")
    b.axvline(0, color=TXT2, lw=1); yy = np.linspace(0, L - 1, 200); b.plot(np.zeros(200) if c == 0 else np.sin(2 * np.pi * (yy - 5.5) / L), yy, color=TXT, lw=2.2); b.set_xlim(-1.25, 1.25); b.axis("off")
    if c:
        b.fill_betweenx(yy, 0, np.sin(2 * np.pi * (yy - 5.5) / L), where=yy > 5.5, color=ORANGE, alpha=.3, lw=0); b.fill_betweenx(yy, 0, np.sin(2 * np.pi * (yy - 5.5) / L), where=yy < 5.5, color=BLUE, alpha=.3, lw=0)
    b.set_title("Magnetfeld:\n" + ("keines" if c == 0 else "auf und ab"), fontsize=9.5, color=TXT)
    e = fig.add_subplot(gs[1, 3 * c:3 * c + 2]); e.barh([1, 0], val, height=.56, color=[ORANGE, BLUE]); e.set_yticks([1, 0]); e.set_yticklabels(["Metall", "Supraleiter"], color=TXT); e.set_xlim(0, .225); e.set_ylim(-.5, 1.5); e.tick_params(axis="y", length=0)
    for k, v in zip((1, 0), val): e.text(max(v, 0) + .004, k, f"{abs(v):.2f}", va="center", color=TXT)
    e.spines["bottom"].set_visible(False); e.set_xticks([]); e.set_title(sub, fontsize=10, color=TXT, loc="left")
fig.savefig(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "notes", "fig", "steifigkeit_feld.png"), bbox_inches="tight")
