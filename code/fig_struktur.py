"""Figures for notes/tutorial_struktur.md: (1) hoppings on the CuO2 plane, DFT bands with the right / wrong one-band Wannier function and the t-t'-t'' band,
(2) cRPA U and V1 against the polarisation cutoff, stiffness against U (values from the lab journal, 14.-16.12.2026).
Usage: python code/fig_struktur.py -> notes/fig/struktur_*.png   (needs the DFT output in hg1201/)"""
import os, json, re
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."); OUT = os.path.join(ROOT, "notes", "fig"); HG = os.path.join(ROOT, "hg1201")
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"; TXT, TXT2, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": TXT2, "axes.labelcolor": TXT, "xtick.color": TXT2, "ytick.color": TXT2,
                     "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 160, "figure.facecolor": "white"})
fig, (a, b) = plt.subplots(1, 2, figsize=(10.5, 4.3), gridspec_kw={"width_ratios": [1, 1.75], "wspace": .2})
a.set_aspect("equal"); a.axis("off"); a.set_xlim(-.6, 3.0); a.set_ylim(-1.0, 2.6)
for x in range(3):
    for y in range(3):
        a.plot(x, y, "o", ms=17, color="#eef4fd", mec=BLUE, mew=1.4, zorder=3)
        for dx, dy in ((.5, 0), (0, .5)):
            if x + dx <= 2 and y + dy <= 2: a.plot(x + dx, y + dy, "o", ms=6, color="white", mec=TXT2, mew=1, zorder=2)
def arr(p, q, c, rad): a.annotate("", xy=q, xytext=p, zorder=5, arrowprops=dict(arrowstyle="-|>", color=c, lw=2.2, connectionstyle=f"arc3,rad={rad}", shrinkA=9, shrinkB=9))
arr((0, 0), (1, 0), BLUE, .35); arr((0, 0), (1, 1), ORANGE, 0); arr((0, 0), (0, 2), AQUA, -.28)
a.text(.5, -.42, "$t$", color=TXT, fontsize=13, ha="center"); a.text(.66, .36, "$t'$", color=TXT, fontsize=13); a.text(-.52, 1.0, "$t''$", color=TXT, fontsize=13, ha="center")
a.text(1, -.85, "groß: Cu, klein: O", ha="center", fontsize=9, color=TXT2)
ef = float(re.search(r"the Fermi energy is\s+([-\d.]+)", open(os.path.join(HG, "scf.out")).read()).group(1))
d = np.loadtxt(os.path.join(HG, "bands.dat.gnu")); k, e = d[:, 0], d[:, 1] - ef; br = np.where(np.diff(k) < 0)[0] + 1
for i, (sk, se) in enumerate(zip(np.split(k, br), np.split(e, br))): b.plot(sk, se, color="#bdbdbd", lw=1, label="DFT, alle Bänder" if i == 0 else None)
for lab, c, ls, t in (("A", ORANGE, "-", "falsches Fenster"), ("B", BLUE, "-", "richtiges Fenster")):
    w = np.loadtxt(os.path.join(HG, f"scan_{lab}/hg1201_band.dat")); b.plot(w[:, 0] * k.max() / w[:, 0].max(), w[:, 1] - ef, color=c, lw=2.4, ls=ls, label="Wannier-Band, " + t)
p = [json.loads(l) for l in open(os.path.join(HG, "hr_params.jsonl"))]; p = [r for r in p if r["label"].startswith("B ")][0]
kn = np.array([0, .5, .5 + .5, 1 + np.sqrt(.5)]); kk = np.linspace(0, kn[-1], 400); X = np.interp(kk, kn, [0, np.pi, np.pi, 0]); Y = np.interp(kk, kn, [0, 0, np.pi, 0])
E = p["eps0"] - 2 * p["t"] * (np.cos(X) + np.cos(Y)) - 4 * p["tp"] * np.cos(X) * np.cos(Y) - 2 * p["tpp"] * (np.cos(2 * X) + np.cos(2 * Y)) - ef
b.plot(kk, E, color=TXT, lw=1.3, ls=(0, (2, 2)), label="nur $t$, $t'$, $t''$")
b.axhline(0, color=TXT2, lw=.8); b.text(.02, .08, "$E_F$", color=TXT2, fontsize=9)
b.set_xlim(0, kn[-1]); b.set_ylim(-3, 3.6); b.set_xticks(kn); b.set_xticklabels(["Γ", "X", "M", "Γ"]); [b.axvline(x, color=GRID, lw=.8, zorder=0) for x in kn]
b.set_ylabel("$E-E_F$ (eV)"); b.legend(frameon=False, fontsize=9, loc="upper left", ncol=2, bbox_to_anchor=(0, 1.17))
fig.savefig(os.path.join(OUT, "struktur_baender.png"), bbox_inches="tight"); plt.close(fig)

fig, (a, b) = plt.subplots(1, 2, figsize=(10.5, 3.6), gridspec_kw={"wspace": .27}); t = .4603
ec = np.array([3, 4, 5, 6]); U = np.array([4.03, 3.59, 3.25, 3.04]) / t; V = np.array([.649, .613, .610, .618]) / t
a.plot(ec, U, "o-", color=BLUE, lw=1.8, ms=6); a.plot(ec, V, "s-", color=AQUA, lw=1.8, ms=5); a.fill_between([6.6, 7.4], 4.2, 5.2, color=BLUE, alpha=.18, lw=0)
a.text(3.1, 7.35, "$U$", fontsize=12); a.text(3.1, 1.75, "$V_1$", fontsize=12); a.text(7.0, 5.35, "hoch-\ngerechnet", ha="center", fontsize=9, color=TXT2)
a.axhline(8, color=TXT, ls="--", lw=1); a.text(7.5, 8.1, "unsere Wahl", ha="right", fontsize=9, color=TXT)
a.set_xlim(2.7, 7.6); a.set_ylim(0, 10); a.set_xlabel("Abschneideenergie der Polarisation (Ry)"); a.set_ylabel("Wechselwirkung / $t$"); a.set_xticks(ec); a.grid(axis="y", color=GRID, lw=.7)
b.errorbar([6, 8, 10], [.1564, .1235, .1022], [.0027, .0036, .0038], fmt="o-", color=BLUE, lw=1.8, ms=6)
b.set_xlabel("$U/t$"); b.set_ylabel(r"$\rho$ auf 12×6 (NQS)"); b.set_ylim(0, .18); b.set_xlim(3.5, 10.6); b.axvspan(4.2, 9.5, color="#f1f1f1", zorder=0, lw=0); b.text(4.35, .012, "ab initio: 4–9.5", fontsize=9, color=TXT2); b.grid(axis="y", color=GRID, lw=.7)
fig.savefig(os.path.join(OUT, "struktur_U.png"), bbox_inches="tight"); plt.close(fig)
