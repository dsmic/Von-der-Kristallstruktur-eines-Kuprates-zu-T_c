"""Figures for notes/grundbegriffe.md: (1) hoppings and U, undoped / doped / striped plane (sketch), (2) phase diagram (sketch, T_c parabola with 97 K at 0.16),
(3) s-wave and d-wave gap on the Fermi line of the Hg1201 band, (4) ring with twist and its allowed wave vectors.
Usage: python code/fig_grundbegriffe.py -> notes/fig/gb_{modell,phasen,luecke,ring}.png"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "notes", "fig")
BLUE, ORANGE, AQUA, TXT, TXT2, GRID = "#257de0", "#f47230", "#00b894", "#1f1f1f", "#6b6b6b", "#e6e6e6"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": TXT2, "axes.labelcolor": TXT, "xtick.color": TXT2, "ytick.color": TXT2,
                     "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 160, "figure.facecolor": "white"})
save = lambda f, n: (f.savefig(os.path.join(OUT, n), bbox_inches="tight"), plt.close(f))

# ---- (1) model
fig, ax = plt.subplots(1, 4, figsize=(13, 3.7), gridspec_kw={"width_ratios": [1, 1, 1, 1], "wspace": .12})
def grid(a, nx, ny):
    for x in range(nx): a.plot([x, x], [0, ny - 1], color=GRID, lw=1, zorder=0)
    for y in range(ny): a.plot([0, nx - 1], [y, y], color=GRID, lw=1, zorder=0)
    a.set_aspect("equal"); a.axis("off"); a.set_xlim(-.6, nx - .4); a.set_ylim(-.6, ny - .4)
def spin(a, x, y, s, h=.3, lw=1.7): a.annotate("", xy=(x, y + s * h), xytext=(x, y - s * h), arrowprops=dict(arrowstyle="-|>", color=BLUE if s > 0 else ORANGE, lw=lw, shrinkA=0, shrinkB=0, mutation_scale=9), zorder=3)
a = ax[0]; grid(a, 5, 5); a.scatter(*np.meshgrid(range(5), range(5)), s=26, color="#bdbdbd", zorder=1)
def hop(p, q, rad, lab, xy):
    a.annotate("", xy=q, xytext=p, arrowprops=dict(arrowstyle="-|>", color=TXT, lw=1.6, connectionstyle=f"arc3,rad={rad}", shrinkA=5, shrinkB=5, mutation_scale=11), zorder=4)
    a.text(*xy, lab, fontsize=13, color=TXT, ha="center", va="center", bbox=dict(fc="white", ec="none", pad=.8), zorder=5)
hop((1, 2), (2, 2), -.35, "$t$", (1.5, 2.42)); hop((1, 2), (2, 1), .0, "$t'$", (1.72, 1.55)); hop((1, 2), (1, 4), .3, "$t''$", (.52, 3.2))
spin(a, .92, 2, 1)
spin(a, 2.9, 3, 1); spin(a, 3.1, 3, -1); a.add_patch(plt.Circle((3, 3), .42, fill=False, ec=TXT2, lw=1.2, ls="--")); a.text(3.0, 3.66, "kostet $U$", fontsize=10.5, color=TXT, ha="center", bbox=dict(fc="white", ec="none", pad=.6))
nx = ny = 8
def plane(a, holes, wall=None):
    grid(a, nx, ny)
    for x in range(nx):
        for y in range(ny):
            if (x, y) in holes: a.scatter([x], [y], s=46, facecolor="white", edgecolor=TXT, lw=1.3, zorder=3)
            else: spin(a, x, y, (1 if (x + y) % 2 == 0 else -1) * (-1 if wall is not None and x > wall else 1), .31, 1.4)
plane(ax[1], set()); plane(ax[2], {(1, 1), (4, 0), (6, 2), (2, 4), (5, 5), (7, 6), (0, 7), (3, 6)}); plane(ax[3], {(3, y) for y in range(8)}, wall=3)
for a, t in zip(ax, ("Die Regeln des Modells", "Undotiert:\nein Elektron pro Platz", "Dotiert (1/8),\nLöcher verteilt", "Dotiert (1/8),\nLöcher in Streifen")): a.set_title(t, fontsize=10.5, color=TXT)
save(fig, "gb_modell.png")

# ---- (2) phase diagram (sketch)
fig, a = plt.subplots(figsize=(6.6, 3.9)); p = np.linspace(.0493, .2707, 300); tc = 97 * (1 - 82.6 * (p - .16)**2)
a.fill_between(p, 0, tc, color=BLUE, alpha=.18, lw=0); a.plot(p, tc, color=BLUE, lw=2)
q = np.linspace(0, .035, 200); tn = 300 * np.sqrt(np.clip(1 - (q / .035)**2, 0, 1)); a.fill_between(q, 0, tn, color=ORANGE, alpha=.18, lw=0); a.plot(q, tn, color=ORANGE, lw=2)
a.text(.0155, 110, "Antiferromagnet, Isolator", fontsize=9, color=TXT, rotation=90, ha="center", va="center"); a.text(.165, 30, "Supraleiter", fontsize=10.5, color=TXT, ha="center"); a.text(.225, 150, "Metall", fontsize=10.5, color=TXT, ha="center")
a.text(.084, 165, "ungewöhnliches\nMetall", fontsize=10, color=TXT2, ha="center")
a.axvline(.125, color=TXT2, lw=1.2, ls=":"); a.text(.127, 222, "1/8: unsere Rechnungen\nam Xu-Punkt", fontsize=9, color=TXT2, va="center")
a.plot([.1063, .16], [74, 97], ls="none", marker="D", ms=8, color=TXT, mec="white", mew=1.2, zorder=5)
a.text(.1035, 82, "74 K", fontsize=9.5, color=TXT, ha="right"); a.text(.16, 107, "97 K", fontsize=9.5, color=TXT, ha="center")
a.set_xlim(0, .3); a.set_ylim(0, 260); a.set_xlabel("Dotierung $p$ (Löcher pro Kupferplatz)"); a.set_ylabel("Temperatur (K)"); a.grid(axis="y", color=GRID, lw=.7); a.set_axisbelow(True)
save(fig, "gb_phasen.png")

# ---- (3) gap on the Fermi line
tp, tpp, n, G = -.19, .18, .875, 39.
eps = lambda x, y: -2 * (np.cos(x) + np.cos(y)) - 4 * tp * np.cos(x) * np.cos(y) - 2 * tpp * (np.cos(2 * x) + np.cos(2 * y))
k = (np.arange(1200) + .5) / 1200 * 2 * np.pi - np.pi; X, Y = np.meshgrid(k, k); E = eps(X, Y); mu = np.sort(E.ravel())[int(n / 2 * E.size)]
fig, (a, b) = plt.subplots(1, 2, figsize=(9.6, 3.9), gridspec_kw={"wspace": .28, "width_ratios": [1, 1.45]})
a.contourf(X, Y, E, levels=[E.min(), mu], colors=["#f1f1f1"]); cs = a.contour(X, Y, E, levels=[mu], linewidths=0)
for s in cs.allsegs[0]:
    d = (np.cos(s[:, 0]) - np.cos(s[:, 1])) / 2; seg = np.stack([s[:-1], s[1:]], 1); dm = (d[1:] + d[:-1]) / 2
    a.add_collection(LineCollection(seg, colors=[BLUE if v > 0 else ORANGE for v in dm], linewidths=.8 + 7 * np.abs(dm), capstyle="projecting"))
    for i in np.where(np.diff(np.sign(d)))[0]: a.plot(*s[i], "o", ms=9, mfc="white", mec=TXT, mew=1.5, zorder=5)
a.set_aspect("equal"); a.set_xlim(-np.pi, np.pi); a.set_ylim(-np.pi, np.pi); a.set_xticks([-np.pi, 0, np.pi], ["−π", "0", "π"]); a.set_yticks([-np.pi, 0, np.pi], ["−π", "0", "π"])
a.set_xlabel("$k_x$"); a.set_ylabel("$k_y$", labelpad=-6); a.text(0, 0, "besetzt", ha="center", va="center", color=TXT2)
# sign of the pair function: (cos kx - cos ky) > 0 near (0, +-pi), < 0 near (+-pi, 0)
for y in (-2.6, 2.6): a.text(0, y, "+", color=BLUE, fontsize=17, ha="center", va="center")
for x in (-2.6, 2.6): a.text(x, 0, "−", color=ORANGE, fontsize=17, ha="center", va="center")
s = max((s for s in cs.allsegs[0] if s[:, 0].mean() > 0 and s[:, 1].mean() > 0), key=len); ang = np.degrees(np.arctan2(np.pi - s[:, 1], np.pi - s[:, 0])); o = np.argsort(ang); d = np.abs(np.cos(s[:, 0]) - np.cos(s[:, 1])) / 2
b.axhline(G, color=TXT2, lw=2, ls="--"); b.plot(ang[o], G * d[o], color=TXT, lw=2.2); b.axhline(8.36, color=TXT2, lw=1.1, ls=":")
b.text(45, G + 1.3, "s-Welle: überall gleich", ha="center", color=TXT2); b.text(17, 13.5, "d-Welle", color=TXT); b.text(88, 9.2, "Wärmeenergie bei 97 K", color=TXT2, fontsize=9, ha="right")
b.plot([45], [0], "o", ms=9, mfc="white", mec=TXT, mew=1.5, zorder=5, clip_on=False); b.annotate("Knoten", xy=(46.5, 1), xytext=(56, 3.0), color=TXT, fontsize=9.5, arrowprops=dict(arrowstyle="-", color=TXT2, lw=.8), va="center")
b.set_xlim(0, 90); b.set_ylim(0, 46); b.set_xticks([0, 45, 90]); b.set_xticklabels(["0°", "45°", "90°"]); b.set_xlabel("Winkel entlang eines Viertels der Fermi-Linie"); b.set_ylabel("Lücke (meV)"); b.grid(axis="y", color=GRID, lw=.7); b.set_axisbelow(True)
save(fig, "gb_luecke.png")

# ---- (4) ring with twist
L = 12; fig, (a, b) = plt.subplots(1, 2, figsize=(9.6, 3.6), gridspec_kw={"wspace": .15, "width_ratios": [1, 1.7]})
ph = np.pi / 2 - 2 * np.pi * np.arange(L) / L; tt = np.linspace(0, 2 * np.pi, 200); a.plot(np.cos(tt), np.sin(tt), color="#bdbdbd", lw=1.4, zorder=0); a.scatter(np.cos(ph), np.sin(ph), s=60, color=TXT2, zorder=2)
c = np.linspace(np.radians(150), np.radians(-155), 100); a.plot(.72 * np.cos(c), .72 * np.sin(c), color=TXT, lw=1.6); a.annotate("", xy=(.72 * np.cos(c[-1]), .72 * np.sin(c[-1])), xytext=(.72 * np.cos(c[-6]), .72 * np.sin(c[-6])), arrowprops=dict(arrowstyle="-|>", color=TXT, lw=1.6, shrinkA=0, shrinkB=0))
a.text(0, 0, "einmal herum:\nPhase $e^{i\\theta}$", ha="center", va="center", fontsize=11, color=TXT); a.set_aspect("equal"); a.axis("off"); a.set_xlim(-1.15, 1.15); a.set_ylim(-1.15, 1.15)
kk = np.linspace(-np.pi, np.pi, 300); b.plot(kk, -2 * np.cos(kk), color="#bdbdbd", lw=1.6, zorder=0)
for th, col, mk, lab in ((0, BLUE, "o", "ohne Twist (PBC)"), (np.pi, ORANGE, "s", "$\\theta=\\pi$ (APBC)")):
    q = (2 * np.pi * np.arange(L) + th) / L; q = (q + np.pi) % (2 * np.pi) - np.pi; b.plot(q, -2 * np.cos(q), mk, color=col, ms=8, mec="white", mew=1, label=lab)
b.annotate("", xy=(np.pi / 12 + .0, -2.28), xytext=(0, -2.28), arrowprops=dict(arrowstyle="-|>", color=TXT, lw=1.2, shrinkA=0, shrinkB=0)); b.text(.36, -2.3, "Verschiebung um $\\theta/L$", fontsize=9.5, color=TXT, va="center")
b.set_ylim(-2.6, 2.9); b.set_xlim(-np.pi - .1, np.pi + .1); b.set_xticks([-np.pi, 0, np.pi], ["−π", "0", "π"]); b.set_xlabel("Wellenvektor $k$"); b.set_ylabel("Energie ($t$)"); b.grid(axis="y", color=GRID, lw=.7); b.set_axisbelow(True); b.legend(frameon=False, fontsize=9.5, loc="upper center", ncol=2)
save(fig, "gb_ring.png"); print("mu", mu)
