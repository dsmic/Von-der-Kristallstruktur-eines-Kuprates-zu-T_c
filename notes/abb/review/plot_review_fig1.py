"""Gutachten-Abbildung 1 (notes/review_struktur_tc.md): (a) Trainingskurven 10x10 Slater vs SBP, (b) Paaramplitude pro Bindung im Vergleich.
Liest nur vorhandene Ausgabedateien; Literaturwerte aus den im Gutachten zitierten Arbeiten (Rende 12x12-Wert aus der Abbildung abgelesen)."""
import re, sys, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

_HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(_HERE, "..", "..", "..", "data", "nqs")
TXT1, TXT2, GRID = "#191919", "#666666", "#e6e6e6"
C1, C2, C3 = "#257de0", "#f47230", "#00b894"   # validated categorical slots 1-3 (dataviz reference palette)

def curve(path, Ns=100):
    it, e = [], []
    for L in open(path):
        m = re.match(r"it (\d+): E=(-?[\d.]+)", L)
        if m:
            it.append(int(m.group(1))); e.append(float(m.group(2)) / Ns)
    return it, e

plt.rcParams.update({"font.size": 9, "axes.edgecolor": TXT2, "axes.labelcolor": TXT1, "xtick.color": TXT2, "ytick.color": TXT2,
                     "axes.spines.top": False, "axes.spines.right": False})
fig = plt.figure(figsize=(11.0, 8.4), layout="constrained")
top, bot = fig.subfigures(2, 1, height_ratios=[1.0, 1.0])
ax, cx = top.subplots(1, 2); bx = bot.subplots(1, 1)

# (a) training curves, energy per site
runs = [("Slater s1010", f"{ROOT}/slater/v/s1010.out", C1, f"{ROOT}/slater/v/s1010.json"),
        ("SBP g1010_A0", f"{ROOT}/q1212b/v5090b/g1010_A0.out", C2, f"{ROOT}/q1212b/v5090b/g1010_A0.json"),
        ("SBP b1010 (wie s1010)", f"{ROOT}/slater/v/b1010.out", C3, f"{ROOT}/slater/v/b1010.json")]
import json
for lab, p, c, js in runs:
    if not os.path.exists(p):
        continue
    it, e = curve(p)
    ax.plot(it, e, color=c, lw=2, label=lab, solid_capstyle="round")
    if os.path.exists(js):
        d = json.load(open(js)); ax.plot([d["iters"]], [d["E"] / 100.0], "o", ms=8, color=c, mec="white", mew=2, zorder=5)
        off = (-10, -14) if "s1010" in p else (6, -3)
        ax.annotate(f"{d['E'] / 100:.4f}", (d["iters"], d["E"] / 100.0), xytext=off, textcoords="offset points", color=TXT1, fontsize=8)
js_c = f"{ROOT}/slater/v/s1010c.json"
if os.path.exists(js_c):
    itc, ec = curve(f"{ROOT}/slater/v/s1010c.out")
    ax.plot([300 + i for i in itc], ec, color=C1, lw=2, ls=(0, (1, 1.5)))
    d = json.load(open(js_c)); ax.plot([500], [d["E"] / 100.0], "o", ms=8, color=C1, mec="white", mew=2, zorder=5)
    ax.annotate(f"{d['E'] / 100:.4f} (s1010c, +200 it)", (500, d["E"] / 100.0), xytext=(-60, 10), textcoords="offset points", color=TXT1, fontsize=8)
ax.axhline(-0.77437, color=TXT2, lw=1, ls=(0, (4, 3)))
ax.text(5, -0.77437 - 0.0012, "Joint 10×5+10×10, 400 it: −0.7744", color=TXT2, fontsize=8, va="top")
ax.set_xlim(0, 560); ax.set_ylim(-0.780, -0.725)
ax.set_xlabel("Iteration"); ax.set_ylabel("E / Platz (Linie: MC-Mittel, Punkt: Endauswertung)")
ax.set_title("(a) 10×10 Hg, AP-x, 44+44", color=TXT1, loc="left", fontsize=10)
ax.grid(axis="y", color=GRID, lw=0.8); ax.legend(frameon=False, loc="upper right", fontsize=8)


# (b) 12x12 training curves
runs12 = [("Slater s1212", f"{ROOT}/slater/v/s1212.out", C1, f"{ROOT}/slater/v/s1212.json"),
          ("SBP g1212_A0", f"{ROOT}/q1212/v5090/g1212_A0.out", C2, f"{ROOT}/q1212/v5090/g1212_A0.json")]
for lab, p_, c, js in runs12:
    if not os.path.exists(p_):
        continue
    it, e = curve(p_, 144)
    cx.plot(it, e, color=c, lw=2, label=lab, solid_capstyle="round")
    if os.path.exists(js):
        d = json.load(open(js)); cx.plot([d["iters"]], [d["E"] / 144.0], "o", ms=8, color=c, mec="white", mew=2, zorder=5)
        cx.annotate(f"{d['E'] / 144:.4f}", (d["iters"], d["E"] / 144.0), xytext=(6, -3), textcoords="offset points", color=TXT1, fontsize=8)
cx.axhline(-109.1694 / 144, color=TXT2, lw=1, ls=(0, (4, 3)))
cx.text(5, -109.1694 / 144 - 0.0012, "g1212_A0b, +200 it: −0.7581", color=TXT2, fontsize=8, va="top")
cx.set_xlim(0, 560); cx.set_ylim(-0.762, -0.725)
cx.set_xlabel("Iteration"); cx.set_ylabel("E / Platz")
cx.set_title("(b) 12×12 Hg, AP/AP, 64+64", color=TXT1, loc="left", fontsize=10)
cx.grid(axis="y", color=GRID, lw=0.8); cx.legend(frameon=False, loc="upper right", fontsize=8)

# (c) pair amplitude per bond Delta_b (project P_d = 4 Delta_b^2)
rows = [  # label, value or (lo, hi), err, project?
    ("CP-AFQMC, t′=−0.2, Limes (Xu 2024)", 0.017, 0.003, False),
    ("SBP Original, t′=−0.2, Limes (Rende 2026)", 0.022, 0.001, False),
    ("SBP Original, t′=−0.2, 12×12 (Rende, abgelesen)", 0.036, 0.001, False),
    ("NN-GPEPS/Pfaffian/NN-fPEPS, t′=−0.2, Limes (Chen 2026)", (0.007, 0.016), None, False),
    ("BCS-Backflow, t′=0, Limes (Chen 2026; tiefster Zustand ≈0)", 0.038, 0.001, False),
    ("mVMC, ab initio Hg1201 mit V_n, Limes (Schmid 2023)", 0.0225, None, False),
    ("Projekt 12×12 / 10×15, Hg (kein Limes)", 0.037, None, True),
    ("Projekt 16×8, Hg, n=0.844 (kein Limes)", (0.027, 0.034), None, True),
    ("Projekt 10×10, Hg (kein Limes)", 0.047, None, True),
]
for i, (lab, v, err, proj) in enumerate(rows[::-1]):
    c = C2 if proj else C1
    if isinstance(v, tuple):
        bx.plot(v, [i, i], color=c, lw=6, solid_capstyle="round", alpha=0.9)
    else:
        if err:
            bx.plot([v - err, v + err], [i, i], color=c, lw=2)
        bx.plot([v], [i], "o", ms=8, color=c, mec="white", mew=2, zorder=5)
bx.set_yticks(range(len(rows))); bx.set_yticklabels([r[0] for r in rows[::-1]], fontsize=8, color=TXT1)
bx.set_xlim(0, 0.05); bx.set_xlabel("Paaramplitude pro Bindung Δ_b  (Projekt: P_d = 4 Δ_b²)")
bx.grid(axis="x", color=GRID, lw=0.8)
bx.set_title("(c) d-Wellen-Paaramplitude, U=8, δ≈1/8", color=TXT1, loc="left", fontsize=10)
from matplotlib.lines import Line2D
bx.legend(handles=[Line2D([], [], marker="o", ls="", color=C1, ms=7, label="Literatur"),
                   Line2D([], [], marker="o", ls="", color=C2, ms=7, label="dieses Projekt")], frameon=False, loc="upper right", fontsize=8)
out = os.path.join(_HERE, "review_fig1.png")
fig.savefig(out, dpi=150); print(out)
