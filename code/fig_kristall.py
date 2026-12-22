"""Figures for notes/tutorial_struktur.md that need no DFT output: (1) from the crystal (hg1201/scf.in: Chmaissem et al. 1993) to the CuO2 plane to the one-band
lattice, (2) hopping elements of the Wannier band against distance (scan_B) and the Fermi line for t only, t-t' and t-t'-t''.
Usage: python code/fig_kristall.py -> notes/fig/struktur_{kristall,fermi}.png"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "notes", "fig")
BLUE, ORANGE, AQUA, GREY, TXT, TXT2, GRID = "#257de0", "#f47230", "#00b894", "#9a9a9a", "#1f1f1f", "#6b6b6b", "#e6e6e6"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": TXT2, "axes.labelcolor": TXT, "xtick.color": TXT2, "ytick.color": TXT2,
                     "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 160, "figure.facecolor": "white"})
save = lambda f, n: (f.savefig(os.path.join(OUT, n), bbox_inches="tight"), plt.close(f))

# ---- (1) crystal -> plane -> lattice
C = 9.5129 / 3.8829; pr = lambda x, y, z: (x + .45 * y, C * z + .28 * y)
AT = [("Hg", 0, 0, 0), ("Hg", 0, 0, 1), ("Ba", .5, .5, .2988), ("Ba", .5, .5, .7012), ("Cu", 0, 0, .5), ("O", .5, 0, .5), ("O", 0, .5, .5), ("O", 0, 0, .2073), ("O", 0, 0, .7927)]
STY = {"Hg": (GREY, 15), "Ba": (AQUA, 17), "Cu": (BLUE, 13), "O": (ORANGE, 8)}
fig, (a, b, c) = plt.subplots(1, 3, figsize=(13.4, 5.2), gridspec_kw={"width_ratios": [1.75, 1.1, 1.1], "wspace": .1})
for x, y in ((0, 0), (1, 0), (0, 1), (1, 1)): a.plot(*zip(pr(x, y, 0), pr(x, y, 1)), color="#c4c4c4", lw=1, zorder=1)
for z in (0, 1): a.plot(*zip(*[pr(*p, z) for p in ((0, 0), (1, 0), (1, 1), (0, 1), (0, 0))]), color="#c4c4c4", lw=1, zorder=1)
a.fill(*zip(*[pr(*p, .5) for p in ((0, 0), (1, 0), (1, 1), (0, 1))]), color=BLUE, alpha=.16, lw=0, zorder=1)
for n, x, y, z in AT:
    for X in ((x, x + 1) if x == 0 else (x,)):
        for Y in ((y, y + 1) if y == 0 else (y,)): a.plot(*pr(X, Y, z), "o", ms=STY[n][1], color=STY[n][0], mec="white", mew=1, zorder=5 - Y)
for z in (0, 1): a.plot(*pr(.5, .5, z), "o", ms=9, mfc="white", mec=ORANGE, mew=1.4, ls="none", zorder=3)
for z, n, t in ((1, "Hg-Ebene", "nimmt den zusätzlichen Sauerstoff\nauf (offene Kreise)"), (.7927, "O über dem Kupfer", "2.8 Å entfernt, in der Ebene 1.9 Å"), (.7012 - .06, "Ba", "Abstandshalter"), (.5, "CuO$_2$-Ebene", "hier entsteht die Supraleitung")):
    u = pr(1, 1, z); a.text(u[0] + .16, u[1] + .06, n, fontsize=10, color=TXT, va="center", weight="bold"); a.text(u[0] + .16, u[1] - .05, t, fontsize=9, color=TXT2, va="top")
a.set_xlim(-.15, 3.05); a.set_title("Der Kristall: acht Atome pro Zelle", fontsize=11, color=TXT, loc="left")
for x in range(4):
    for y in range(4):
        b.plot(x, y, "o", ms=17, color=BLUE, mec="white", mew=1, zorder=3)
        if x < 3: b.plot(x + .5, y, "o", ms=9, color=ORANGE, mec="white", mew=1, zorder=2)
        if y < 3: b.plot(x, y + .5, "o", ms=9, color=ORANGE, mec="white", mew=1, zorder=2)
b.add_patch(plt.Rectangle((1, 1), 1, 1, fill=False, ec=TXT2, lw=1.2, ls="--")); b.text(1.5, 1.5, "3.88 Å", ha="center", va="center", fontsize=9, color=TXT2)
b.set_title("Eine Ebene von oben", fontsize=11, color=TXT, loc="left"); b.text(1.5, -.62, "blau: Kupfer, orange: Sauerstoff", fontsize=9, color=TXT2, ha="center")
for i in range(4): c.plot([0, 3], [i, i], color=GRID, lw=1.2, zorder=1); c.plot([i, i], [0, 3], color=GRID, lw=1.2, zorder=1)
c.scatter(*np.meshgrid(range(4), range(4)), s=70, color=BLUE, zorder=2)
ar = lambda p, q, col, r=0., s=8: c.annotate("", xy=q, xytext=p, zorder=5, arrowprops=dict(arrowstyle="-|>", color=col, lw=2, connectionstyle=f"arc3,rad={r}", shrinkA=s, shrinkB=s))
ar((0, 1), (1, 1), TXT, -.4); c.text(.5, 1.36, "$t$", fontsize=13, color=TXT, ha="center")
ar((1.88, 1.7), (1.88, 2.34), TXT, 0, 0); c.annotate("", xy=(2.12, 1.66), xytext=(2.12, 2.3), arrowprops=dict(arrowstyle="-|>", color=TXT, lw=2, shrinkA=0, shrinkB=0), zorder=5)
c.add_patch(plt.Circle((2, 2), .47, fill=False, ec=TXT2, lw=1.2, ls="--")); c.text(2.56, 2.42, "$U$", fontsize=13, color=TXT)
c.set_title("Das Modell: ein Orbital pro Kupfer", fontsize=11, color=TXT, loc="left"); c.text(1.5, -.62, "Hüpfen $t$, Abstoßung $U$", fontsize=9, color=TXT2, ha="center")
for q in (a, b, c): q.set_aspect("equal", anchor="N"); q.axis("off")
for q in (b, c): q.set_xlim(-.4, 3.4); q.set_ylim(-.8, 3.4)
save(fig, "struktur_kristall.png")

# ---- (2) hoppings against distance; Fermi lines. |H(R)| in meV of the Wannier band, window B (hg1201_hr.dat, run of 22.12.2026)
H = {(1, 0): 461.4, (1, 1): 87.6, (2, 0): 83.5, (2, 1): 10.6, (2, 2): 5.8, (3, 0): 19.3, (3, 1): 3.8, (4, 0): 5.5, (3, 2): 2.4}; HZ = 7.75
fig, (a, b) = plt.subplots(1, 2, figsize=(10.6, 4.0), gridspec_kw={"width_ratios": [1.3, 1], "wspace": .2}); NAME = {(1, 0): "$t$", (1, 1): "$t'$", (2, 0): "$t''$"}
for k, v in H.items():
    m = k in NAME; r = np.hypot(*k); a.plot([r, r], [1, v], color=BLUE if m else "#c4c4c4", lw=2, zorder=1); a.plot(r, v, "o", ms=9 if m else 7, color=BLUE if m else GREY, mec="white", mew=1, zorder=3)
    a.text(r + (.07 if m else .06), v, NAME.get(k, f"({k[0]},{k[1]})"), fontsize=13 if m else 8.5, color=TXT if m else TXT2, ha="left", va="center")
a.axhline(HZ, color=ORANGE, lw=1.4, ls="--", zorder=0); a.text(4.28, HZ * 1.1, "zur Nachbarebene", fontsize=9, color=TXT, va="bottom", ha="right")
a.set_yscale("log"); a.set_ylim(1, 900); a.set_xlim(.6, 4.3); a.set_yticks([1, 10, 100]); a.set_yticklabels(["1", "10", "100"]); a.minorticks_off(); a.set_xlabel("Abstand (Gitterkonstanten)"); a.set_ylabel("Größe des Hüpfterms (meV)"); a.grid(axis="y", color=GRID, lw=.7); a.set_axisbelow(True)
k = (np.arange(1000) + .5) / 1000 * 2 * np.pi - np.pi; X, Y = np.meshgrid(k, k); n = .875
for (tp, tpp), col, ls, lab in (((0, 0), GREY, "--", "nur $t$"), ((-.2, 0), ORANGE, "-", "$t$, $t'$ (Xu-Punkt)"), ((-.19, .181), BLUE, "-", "$t$, $t'$, $t''$ (Hg1201)")):
    E = -2 * (np.cos(X) + np.cos(Y)) - 4 * tp * np.cos(X) * np.cos(Y) - 2 * tpp * (np.cos(2 * X) + np.cos(2 * Y)); mu = np.sort(E.ravel())[int(n / 2 * E.size)]
    b.contour(X, Y, E, levels=[mu], colors=[col], linewidths=2, linestyles=ls); b.plot([], [], color=col, lw=2, ls=ls, label=lab)
b.set_aspect("equal"); b.set_xticks([-np.pi, 0, np.pi], ["−π", "0", "π"]); b.set_yticks([-np.pi, 0, np.pi], ["−π", "0", "π"]); b.set_xlabel("$k_x$"); b.set_ylabel("$k_y$", labelpad=-6)
b.legend(frameon=False, fontsize=9.5, loc="center left", bbox_to_anchor=(1.02, .5), handlelength=1.8); b.text(0, 0, "besetzt", color=TXT2, ha="center", va="center", fontsize=9)
save(fig, "struktur_fermi.png")
