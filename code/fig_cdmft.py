"""Figures of notes/tutorial_cluster_dmft.md; numbers from code/ref/cdmft.json (made by code/cdmft_ref.py) and, for the single-site example, from code/tut_cdmft.py (20 s).
Usage: python code/fig_cdmft.py -> notes/fig/dmft_*.png"""
import os, json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyBboxPatch, FancyArrowPatch
import tut_cdmft as tut
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."); REF = json.load(open(os.path.join(ROOT, "code", "ref", "cdmft.json"))); FIG = os.path.join(ROOT, "notes", "fig")
TXT, TXT2, GRID, BLUE, ORANGE, VIOLET, GRAY = "#1f1f1f", "#6b6b6b", "#e6e6e6", "#257de0", "#e8702a", "#6a4ce2", "#8a8a8a"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": TXT2, "axes.labelcolor": TXT, "xtick.color": TXT2, "ytick.color": TXT2, "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 160, "figure.facecolor": "white", "axes.titlesize": 11, "axes.titlelocation": "left", "axes.titlecolor": TXT})
def grid(*axs): [(a.grid(color=GRID, lw=.7), a.set_axisbelow(True)) for a in axs]
def save(name): plt.savefig(os.path.join(FIG, name), bbox_inches="tight"); plt.close(); print(name)

# --- scheme
fig, (a, b, d) = plt.subplots(1, 3, figsize=(13.6, 4.5), gridspec_kw={"wspace": .06, "width_ratios": [1, 1.15, 1.15]})
for i in range(3):
    for j in range(3):
        m = i == j == 1; a.add_patch(FancyBboxPatch((2 * i - .32, 2 * j - .32), 1.64, 1.64, boxstyle="round,pad=.06", fc="#dbeafb" if m else "#f4f4f4", ec=BLUE if m else "#c9c9c9", lw=2 if m else 1))
for i in range(6): a.plot([i, i], [-.7, 5.7], color="#c4c4c4", lw=1, zorder=1); a.plot([-.7, 5.7], [i, i], color="#c4c4c4", lw=1, zorder=1)
X, Y = np.meshgrid(range(6), range(6)); a.plot(X.ravel(), Y.ravel(), "o", color=TXT, ms=6, zorder=3); a.set_title("Kristall: überall dasselbe 2×2-Stück"); a.set_xlim(-.9, 5.9); a.set_ylim(-.9, 5.9); a.set_aspect("equal"); a.axis("off")
b.add_patch(FancyBboxPatch((-.75, -.75), 1.5, 1.5, boxstyle="round,pad=.08", fc="#dbeafb", ec=BLUE, lw=2)); q = np.array([(-.45, -.45), (.45, -.45), (.45, .45), (-.45, .45), (-.45, -.45)]); b.plot(q[:, 0], q[:, 1], "o-", color=TXT, ms=9, lw=1.6, zorder=3); b.text(0, 0, "exakt", ha="center", va="center", color=TXT, fontsize=9)
for (ux, uy), nm, col in (((0, 1), "$K=(0,0)$: keine Paarung", GRAY), ((0, -1), r"$K=(\pi,\pi)$: keine Paarung", GRAY), ((1, 0), r"$K=(\pi,0)$: Paarung $+$", ORANGE), ((-1, 0), r"$K=(0,\pi)$: Paarung $-$", VIOLET)):
    for s in (-.54, -.18, .18, .54): P = (1.75 * ux + s * uy, 1.75 * uy + s * ux); b.plot([.84 * ux + .4 * s * uy, P[0]], [.84 * uy + .4 * s * ux, P[1]], color=col, lw=1.3); b.plot(*P, "s", color=col, ms=9)
    b.text(*((2.0 * ux, 2.12 * uy) if uy else (1.75 * ux, -.92)), nm, ha="center", va="center", color=TXT, fontsize=9)
b.set_title("Cluster mit Bad (16 Zustände)"); b.set_xlim(-2.75, 2.75); b.set_ylim(-2.4, 2.4); b.set_aspect("equal"); b.axis("off")
S = ["Bad wählen: $\\varepsilon_l,\\ v_l$", "Cluster und Bad exakt lösen\n→ $G_\\mathrm{Cluster}$", "Selbstenergie $\\Sigma(i\\omega)$", "in alle Stücke des Kristalls einsetzen\n→ $G_\\mathrm{Gitter}$, Dichte, Paarung", "neues Bad daran anpassen,\n$\\mu$ nachstellen"]
for k, s in enumerate(S): y = 4.4 - k * 1.1; d.add_patch(FancyBboxPatch((.4, y - .36), 5.0, .72, boxstyle="round,pad=.05", fc="#dbeafb" if k == 1 else "#f7f7f7", ec=BLUE if k == 1 else "#b9b9b9", lw=1.4)); d.text(2.9, y, s, ha="center", va="center", color=TXT, fontsize=10)
for k in range(4): d.add_patch(FancyArrowPatch((2.9, 4.4 - k * 1.1 - .42), (2.9, 4.4 - (k + 1) * 1.1 + .42), arrowstyle="-|>", mutation_scale=13, color=TXT2))
d.add_patch(FancyArrowPatch((5.5, 0), (5.5, 4.4), connectionstyle="arc3,rad=.32", arrowstyle="-|>", mutation_scale=15, color=BLUE, lw=1.8)); d.text(6.78, 2.2, "bis sich nichts\nmehr ändert", rotation=90, ha="center", va="center", color=TXT, fontsize=10)
d.set_title("Schleife"); d.set_xlim(.1, 7.2); d.set_ylim(-.6, 5); d.axis("off"); save("dmft_schema.png")

# --- single site
p = np.array([.3, .8, .2, .3, .2]); T = []
for U in (0., .5, 1., 1.5, 2., 2.25, 2.5, 2.75, 3., 3.5): p, Z, docc, *_ = tut.dmft(U, p); T.append((U, Z, docc))
T = np.array(T); fig, (a, b) = plt.subplots(1, 2, figsize=(10, 3.5), gridspec_kw={"wspace": .27}); a.plot(T[:, 0], T[:, 1], "o-", color=BLUE, lw=2, ms=6); b.plot(T[:, 0], T[:, 2], "o-", color=BLUE, lw=2, ms=6); grid(a, b)
for h in (a, b): h.axvline(2.94, color=TXT2, ls=":", lw=1.5); h.set_xlabel("Abstoßung $U/D$"); h.set_ylim(0)
a.text(2.88, .82, "Mott-Übergang\n(genau)", ha="right", color=TXT2, fontsize=9); a.set_title("Quasiteilchengewicht $Z$"); b.set_title("Doppelbesetzung"); b.axhline(.25, color=TXT2, lw=1, ls="--"); b.text(2.88, .243, "ohne Wechselwirkung", ha="right", va="top", color=TXT2, fontsize=9); b.set_ylim(0, .27); save("dmft_bethe.png")

# --- convergence and grids
fig, (a, b) = plt.subplots(1, 2, figsize=(11, 3.7), gridspec_kw={"wspace": .25})
for k, col, mk, nm in (("hg_lin", GRAY, "s", "lineare Mischung"), ("hg_and4", BLUE, "o", "Anderson-Mischung")): y = [h["change"] for h in REF["mixing"][k]]; a.semilogy(range(1, len(y) + 1), y, mk + "-", color=col, lw=2, ms=6, label=nm)
a.axhline(2e-4, color=TXT2, ls=":", lw=1.5); a.text(1, 2.2e-4, "Abbruchgrenze", va="bottom", color=TXT2, fontsize=9); a.set_xlabel("Iteration"); a.set_title("Änderung des Bades (Hg, Dotierung 0.125)"); a.legend(frameon=False); grid(a, b)
for nw, col, kw, nm in (("120", ORANGE, dict(mfc="white"), "120 Frequenzen"), ("480", BLUE, {}, "480 Frequenzen")): D = REF["grid"][nw]; x = np.array([int(k) for k in D]); y = np.array(list(D.values())); b.plot(x, y, "o-", color=col, lw=1.6, ms=6, label=nm, **kw)
b.set_xlabel("Impulsgitter $n_k\\times n_k$ (reduzierte Zone)"); b.set_title(r"Steifigkeit $\rho/t$ ($t'=-0.3$, $t''=0.2$, Dotierung 0.125)"); b.legend(frameon=False); save("dmft_konvergenz.png")

# --- results (cellular DMFT)
SET = (("wa", "$t'=t''=0$", GRAY, "s"), ("wb", "$t'=-0.3,\\ t''=0.2$", VIOLET, "^"), ("hg", "Hg1201", BLUE, "o"), ("xu", "Xu-Punkt", ORANGE, "v")); B16, B24 = REF["b16"], REF["b24"]
fig, (a, b) = plt.subplots(1, 2, figsize=(11.4, 4.2), gridspec_kw={"wspace": .22}); grid(a, b)
for s, nm, col, mk in SET:
    P = [B16[s + d] for d in ("_125", "_160")]; x = [q["x"] for q in P]; a.plot(x, [q["rho"] for q in P], mk + "-", color=col, lw=2, ms=8, label=nm); b.plot(x, [q["cc"] for q in P], mk + "-", color=col, lw=2, ms=8, label=nm)
    for d in ("_125", "_160"):
        if s + d in B24: a.plot(B24[s + d]["x"] + .0012, B24[s + d]["rho"], mk, color=col, mfc="white", ms=8, mew=1.6)
a.plot([.09, .15, .16, .185, .20, .23], [.0324, .0384, .0423, .0506, .0487, .0480], "D-", color=TXT, ms=6, lw=1, label="Hg1201, gemessen"); a.plot([], [], "o", color=TXT2, mfc="white", ms=8, label="offen: 24 Badzustände")
a.set_ylim(0, .085); b.set_ylim(0, .034); a.set_title(r"Steifigkeit $\rho/t$, Cellular DMFT"); b.set_title("Paaramplitude pro Bindung"); [h.set_xlabel("Dotierung") for h in (a, b)]; a.set_xlim(.085, .19); b.set_xlim(.115, .17); a.legend(frameon=False, fontsize=9, ncol=2, loc="lower left"); b.legend(frameon=False, fontsize=9, loc="lower left"); save("dmft_ergebnis.png")

# --- strength of the field
fig, a = plt.subplots(figsize=(6.6, 3.9)); grid(a); X = lambda q: ([float(k) for k in q["rhoA"]], list(q["rhoA"].values()))
for q, col, mk, nm in ((B24["wb_125"], VIOLET, "^", "$t'=-0.3,\\ t''=0.2$, 24 Badzustände"), (B16["wb_125"], "#b3a3ee", "^", "$t'=-0.3,\\ t''=0.2$, 16"), (B24["hg_125"], BLUE, "o", "Hg1201, 24")):
    x, y = X(q); a.semilogx(x, y, mk + "-", color=col, lw=2, ms=7, label=nm); a.plot(4e-4, q["rho"], mk, color=col, mfc="white", ms=9, mew=1.6)
a.axvline(.01, color=TXT2, ls=":", lw=1.4); a.text(.0105, .0725, "Feld bei Wang et al.", color=TXT2, fontsize=9); a.set_xlabel("Feldstärke $A$"); a.set_ylim(.03, .076); a.set_xticks([4e-4, 1e-3, 1e-2, 3e-2]); a.set_xticklabels(["$\\to 0$", "0.001", "0.01", "0.03"]); a.minorticks_off(); a.set_title(r"Steifigkeit $\rho/t$, Dotierung 0.125"); a.legend(frameon=False, fontsize=9, loc="lower left"); save("dmft_feld.png")

# --- cellular DMFT against DCA
O = (("wa", "$t'=t''=0$"), ("xu", "Xu-Punkt"), ("hg", "Hg1201"), ("wb", "$t'=-0.3$\n$t''=0.2$")); fig, a = plt.subplots(figsize=(6.8, 3.8)); a.grid(axis="y", color=GRID, lw=.7); a.set_axisbelow(True); D16 = REF["dca16"]
for k, (s, nm) in enumerate(O):
    for o, v, col, l in ((-.19, B16[s + "_125"]["rho"], BLUE, "Cellular DMFT (offene Kanten)"), (.19, D16[s + "_wang"]["rho"], ORANGE, "DCA (periodisch)")): a.bar(k + o, v, .35, color=col, label=l if k == 0 else None); a.text(k + o, v + .001, f"{v:.3f}", ha="center", color=TXT, fontsize=9)
a.set_xticks(range(4)); a.set_xticklabels([n for _, n in O]); a.set_ylim(0, .105); a.set_title(r"Steifigkeit $\rho/t$, Dotierung 0.125, 16 Badzustände"); a.legend(frameon=False, fontsize=9, loc="upper left", ncol=2); save("dmft_dca.png")

# --- self-energy
w = np.array(REF["w"]); fig, ax = plt.subplots(1, 3, figsize=(13, 3.7), gridspec_kw={"wspace": .25}); grid(*ax); KN = (("$(0,0)$", GRAY), (r"$(\pi,\pi)$", VIOLET), (r"$(\pi,0)$, Antiknoten", BLUE))
for h, d, nm in ((ax[0], "_125", "0.125"), (ax[1], "_160", "0.16")):
    for K, (k, col) in enumerate(KN): h.plot(w, B16["hg" + d]["imS"][K], color=col, lw=2, label=k)
    h.set_title(r"$\mathrm{Im}\,\Sigma_K(i\omega)/t$, Dotierung " + nm); h.set_xlim(0, 4); h.set_ylim(-2.6, 0)
ax[0].legend(frameon=False, title="Clusterimpuls")
for d, nm, ls in (("_125", "0.125", "-"), ("_160", "0.16", "--")): ax[2].plot(w, np.abs(B16["hg" + d]["San"]), color=BLUE, ls=ls, lw=2, label="Dotierung " + nm)
ax[2].set_title(r"Paarungsteil am Antiknoten, $|\Sigma_\mathrm{an}|/t$"); ax[2].set_xlim(0, 4); ax[2].set_ylim(0); ax[2].legend(frameon=False); [h.set_xlabel(r"Frequenz $\omega/t$") for h in ax]; save("dmft_selbstenergie.png")
