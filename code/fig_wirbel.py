"""Figure for notes/tutorial_dqmc.md: phase of the pairs (arrow = direction of the phase at each site) around a single vortex and around a vortex-antivortex pair;
colour = local kinetic energy of the phase twist (1/2) sum (difference to the neighbours)^2, log scale. Usage: python code/fig_wirbel.py -> notes/fig/dqmc_wirbel.png"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "notes", "fig"); BLUE, ORANGE, TXT, TXT2 = "#257de0", "#f47230", "#1f1f1f", "#6b6b6b"
plt.rcParams.update({"font.size": 10, "savefig.dpi": 160, "figure.facecolor": "white"}); L = 14; g = np.arange(L) - (L - 1) / 2; X, Y = np.meshgrid(g, g)
cm = LinearSegmentedColormap.from_list("b", ["#ffffff", "#fbd3bd", ORANGE]); w = lambda d: (d + np.pi) % (2 * np.pi) - np.pi
def energy(x, y, V):   # gradient of the phase of the vortices V = (x0, y0, sign), squared
    gx = sum(-s * (y - b) / ((x - a) ** 2 + (y - b) ** 2 + .25) for a, b, s in V); gy = sum(s * (x - a) / ((x - a) ** 2 + (y - b) ** 2 + .25) for a, b, s in V); return (gx ** 2 + gy ** 2) / 2
f = np.linspace(-L / 2, L / 2, 300); FX, FY = np.meshgrid(f, f); fig, ax = plt.subplots(1, 2, figsize=(9.6, 4.9), gridspec_kw={"wspace": .08})
for a, V, ttl, sub in ((ax[0], [(0, 0, 1)], "Ein einzelner Wirbel", "Die Verdrehung reicht bis zum Rand:\nEnergie wächst mit $\\ln L$"), (ax[1], [(-2, 0, 1), (2, 0, -1)], "Wirbel und Gegenwirbel", "Weiter weg heben sie sich auf:\nkostet nur wenig")):
    a.imshow(np.log10(energy(FX, FY, V)), origin="lower", extent=[-L / 2, L / 2] * 2, cmap=cm, vmin=-2.6, vmax=.3)
    th = sum(s * np.arctan2(Y - b, X - c) for c, b, s in V) + (np.pi / 2 if len(V) == 1 else np.pi / 2)
    a.quiver(X, Y, np.cos(th), np.sin(th), pivot="mid", color=TXT, scale=19, width=.0055, headwidth=4.2, headlength=4.6, headaxislength=4.2)
    for c, b, s in V: a.plot(c, b, "o", ms=11, color=BLUE if s > 0 else "white", mec=BLUE, mew=2.2, zorder=5)
    a.set_xticks([]); a.set_yticks([]); [q.set_color("#d9d9d9") for q in a.spines.values()]; a.set_title(ttl, fontsize=11.5, color=TXT, loc="left"); a.set_xlabel(sub, fontsize=10, color=TXT2, labelpad=7)
fig.savefig(os.path.join(OUT, "dqmc_wirbel.png"), bbox_inches="tight")
