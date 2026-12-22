"""Figures for notes/tutorial_nqs.md: (1) schematic of the SBP ansatz, (2) 4x4 example (data/nqs/tut44, code/runs/i9/run_tut44.sh): training
curve against ED and E(A) with the slopes from the current. Usage: python code/fig_nqs.py -> notes/fig/nqs_*.png"""
import os, json, re
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Circle

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
OUT, DAT = os.path.join(ROOT, "notes", "fig"), os.path.join(ROOT, "data", "nqs", "tut44")
BLUE, ORANGE, AQUA, VIOLET = "#257de0", "#f47230", "#00b894", "#6a4ce2"
TXT, TXT2, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": TXT2, "axes.labelcolor": TXT, "xtick.color": TXT2, "ytick.color": TXT2,
                     "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 160, "figure.facecolor": "white"})

# ---------------- Fig 1: schematic ----------------
fig, ax = plt.subplots(figsize=(10.5, 4.1)); ax.set_xlim(0, 21); ax.set_ylim(0, 8.2); ax.axis("off")
def box(x, y, w, h, txt, fc, ec, fs=9.5):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.15", fc=fc, ec=ec, lw=1.2))
    ax.text(x + w / 2, y + h / 2, txt, ha="center", va="center", fontsize=fs, color=TXT)
def arr(x0, y0, x1, y1): ax.annotate("", xy=(x1, y1), xytext=(x0, y0), arrowprops=dict(arrowstyle="->", color=TXT2, lw=1.2))
rng = np.random.default_rng(3)
for k, (lab, col) in enumerate((("Spin auf", BLUE), ("Spin ab", ORANGE))):
    oc = np.zeros(16, int); oc[rng.choice(16, 5, replace=False)] = 1
    for i in range(16):
        ax.add_patch(Circle((0.5 + 0.55 * (i % 4), 6.6 - 0.55 * (i // 4) - 2.9 * k), 0.18, fc=col if oc[i] else "white", ec=col, lw=1))
    ax.text(1.3, 7.05 - 2.9 * k, lab, ha="center", fontsize=9, color=TXT2)
ax.text(1.3, 1.25, "Konfiguration $x$:\nwer sitzt wo", ha="center", va="center", fontsize=9.5, color=TXT)
arr(2.7, 4.1, 3.5, 4.1); box(3.6, 3.0, 2.2, 2.2, "ein Token\nje Platz\nund Spin", "#f4f4f4", TXT2)
arr(5.9, 4.1, 6.6, 4.1); box(6.7, 2.5, 3.3, 3.2, "Transformer\n(2–4 Schichten)\n\nGewichte nur vom\nAbstand $i-j$", "#f0edfc", VIOLET)
arr(10.1, 4.1, 10.8, 4.1); box(10.9, 3.0, 2.4, 2.2, "Merkmale\n$y_i^{\\uparrow}(x),\\ y_j^{\\downarrow}(x)$", "#f0edfc", VIOLET)
box(14.0, 5.5, 3.7, 1.4, "$f_0(i-j)$\nfeste Paarfunktion", "#eef4fd", BLUE)
box(14.0, 1.4, 3.7, 1.4, "$e^{-\\lambda|i-j|}\\,W\\cdot y^{\\uparrow}y^{\\downarrow}$\nBackflow", "#f0edfc", VIOLET)
arr(13.4, 3.7, 14.0, 2.8); ax.text(15.85, 4.15, "$f_{ij}(x)\\ =\\ $ Summe", ha="center", va="center", fontsize=10.5, color=TXT)
arr(15.85, 5.4, 15.85, 4.6); arr(15.85, 2.9, 15.85, 3.7); arr(17.5, 4.15, 18.1, 4.15)
box(18.2, 3.0, 2.6, 2.2, "$\\psi(x)=$\n$\\det f_{ij}(x)$\nbesetzte $i,j$", "#e6f7f2", AQUA)
fig.savefig(os.path.join(OUT, "nqs_schema.png"), bbox_inches="tight"); plt.close(fig)

# ---------------- Fig 2: 4x4 example ----------------
if os.path.exists(os.path.join(DAT, "ex_A0.2.json")):
    J = {t: json.load(open(os.path.join(DAT, f"ex_{t}.json"))) for t in ("A0", "slater", "A0.1", "A0.2")}
    ED = {0: -17.5103666949, .1: -17.4672214855, .2: -17.3402974922, .3: -17.1382019934}
    cur = lambda t: float(re.search(r"current <dH/dA_x> = (\S+)", open(os.path.join(DAT, f"ex_{t}.out")).read()).group(1))
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10.5, 3.7), gridspec_kw={"wspace": .3})
    for t, c, l in (("A0", BLUE, "mit Paarteil (SBP)"), ("slater", ORANGE, "ohne Paarteil (Slater)")):
        h = np.array(J[t]["hist"]); a1.plot(5 * np.arange(len(h)) + 1, h, color=c, lw=1.6, label=l)
    a1.axhline(ED[0], color=TXT, lw=1, ls="--", label="exakt (ED)"); a1.axvspan(400, 600, color="#f4f4f4", zorder=0)
    a1.text(500, -17.27, "Lernrate\nfällt", ha="center", fontsize=9, color=TXT2)
    a1.set_ylim(-17.54, -17.2); a1.set_xlabel("Trainingsschritt"); a1.set_ylabel("Energie ($t$)"); a1.legend(frameon=False, fontsize=9, loc="upper left", bbox_to_anchor=(.12, 1.0)); a1.grid(axis="y", color=GRID, lw=.7)
    x = np.linspace(0, .25, 60); p = np.polyfit(np.array(list(ED)) ** 2, list(ED.values()), 2); a2.plot(x, np.polyval(p, x ** 2), color=TXT, lw=1, ls="--", label="exakt (ED)")
    for t, A in (("A0", 0.), ("A0.1", .1), ("A0.2", .2)):
        e, s = J[t]["E"], cur(t); a2.errorbar(A, e, yerr=J[t]["dE"], fmt="o", color=BLUE, ms=6, label="NQS: Energie" if A == 0 else None)
        a2.plot([A - .025, A + .025], [e - .025 * s, e + .025 * s], color=AQUA, lw=2.4, label="NQS: Steigung aus dem Strom" if A == 0 else None, zorder=3)
    a2.set_xlabel("Twist $A$ (Phase pro Bindung)"); a2.set_ylabel("Energie ($t$)"); a2.legend(frameon=False, fontsize=9); a2.grid(axis="y", color=GRID, lw=.7)
    fig.savefig(os.path.join(OUT, "nqs_beispiel44.png"), bbox_inches="tight"); plt.close(fig)
