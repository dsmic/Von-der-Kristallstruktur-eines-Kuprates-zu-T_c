"""Figures for notes/tutorial_vafqmc.md: (1) schematic of the VAFQMC wave function, (2) E(theta) of the attractive 8x8 positive control
(pair winding n = 0 / 1, data/nqs/v3060t/run/pc_s*_n*.json). Usage: python code/fig_vafqmc.py -> notes/fig/vafqmc_*.png"""
import os, json, glob
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
OUT = os.path.join(ROOT, "notes", "fig")
BLUE, ORANGE, AQUA, VIOLET = "#257de0", "#f47230", "#00b894", "#6a4ce2"
TXT, TXT2, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": TXT2, "axes.labelcolor": TXT, "xtick.color": TXT2, "ytick.color": TXT2,
                     "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 160, "figure.facecolor": "white"})

# ---------------- Fig 1: schematic ----------------
fig, ax = plt.subplots(figsize=(10.5, 3.4)); ax.set_xlim(0, 21); ax.set_ylim(0, 6.2); ax.axis("off")
def box(x, y, w, h, txt, fc, ec, fs=9.5):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.15", fc=fc, ec=ec, lw=1.2))
    ax.text(x + w / 2, y + h / 2, txt, ha="center", va="center", fontsize=fs, color=TXT)
y0 = 2.3
box(0.2, y0, 1.6, 1.4, r"$\langle\Phi_{MF}|$", "#eef4fd", BLUE)
xs = 2.2
for k, (lab, fc, ec) in enumerate([(r"$e^{-\Delta\tau_0 h}$", "#f4f4f4", TXT2), (r"$e^{\lambda x'_1 \hat m}$", "#fdeee6", ORANGE),
                                   (r"$e^{-\Delta\tau_1 h}$", "#f4f4f4", TXT2), (r"$\cdots$", "white", "white"),
                                   (r"$e^{\lambda x'_n \hat m}$", "#fdeee6", ORANGE), (r"$e^{-\Delta\tau_n h}$", "#f4f4f4", TXT2)]):
    box(xs, y0, 1.25, 1.4, lab, fc, ec); xs += 1.4
ax.text(xs - 0.1, y0 + 0.7, r"$\cdot$", fontsize=18, ha="center", va="center")
xs += 0.15
for k, (lab, fc, ec) in enumerate([(r"$e^{-\Delta\tau_n h}$", "#f4f4f4", TXT2), (r"$e^{\lambda x_n \hat m}$", "#e6f7f2", AQUA), (r"$\cdots$", "white", "white"),
                                   (r"$e^{-\Delta\tau_1 h}$", "#f4f4f4", TXT2), (r"$e^{\lambda x_1 \hat m}$", "#e6f7f2", AQUA), (r"$e^{-\Delta\tau_0 h}$", "#f4f4f4", TXT2)]):
    box(xs, y0, 1.25, 1.4, lab, fc, ec); xs += 1.4
box(xs + 0.05, y0, 1.6, 1.4, r"$|\Phi_{MF}\rangle$", "#eef4fd", BLUE)
ax.annotate("", xy=(2.2, 4.3), xytext=(10.6, 4.3), arrowprops=dict(arrowstyle="<->", color=ORANGE, lw=1.2))
ax.text(6.4, 4.6, r"Bra-Propagator $\langle\Psi(x')|$: Felder $x'$", ha="center", fontsize=9.5, color=TXT)
ax.annotate("", xy=(10.95, 4.3), xytext=(19.35, 4.3), arrowprops=dict(arrowstyle="<->", color=AQUA, lw=1.2))
ax.text(15.15, 4.6, r"Ket-Propagator $|\Psi(x)\rangle$: Felder $x$", ha="center", fontsize=9.5, color=TXT)
ax.text(10.5, 1.45, r"$n$ Schichten (bei uns 4), Schrittweiten $\Delta\tau_l$ aus $w$, Gesamtzeit $\tau$;  $h = h(t, t', t'', D_{AF}, \mu, \Delta)$ variationell;  "
        r"$\lambda = c\,\mathrm{arccosh}\,e^{U\Delta\tau/2}$", ha="center", fontsize=9, color=TXT2)
ax.text(10.5, 0.75, r"$\Psi = \sum_x |\Psi(x)\rangle$, jede Feldkonfiguration $x$ ist eine Slater-Determinante (bzw. ein BCS-Zustand)", ha="center", fontsize=9, color=TXT2)
ax.text(10.5, 0.1, r"$E = \sum_{x',x} \langle\Psi(x')|H|\Psi(x)\rangle \,/\, \sum_{x',x}\langle\Psi(x')|\Psi(x)\rangle$, gesampelt mit $|\langle\Psi(x')|\Psi(x)\rangle|$",
        ha="center", fontsize=9, color=TXT2)
fig.tight_layout(); fig.savefig(os.path.join(OUT, "vafqmc_schema.png")); plt.close(fig)

# ---------------- Fig 2: positive control E(theta) ----------------
rows = []
for f in glob.glob(os.path.join(ROOT, "data/nqs/v3060t/run/pc_s*_n*.json")):
    d = json.load(open(f)); s = float(d["tsx"]); n = d["wind"][0]
    if s == -0.5:            # theta = -pi with n = 0 has the same |phase mismatch| as theta = +pi with n = 0; n = 1 there is mismatch 2 pi
        if n != 0: continue
        s = 0.5
    rows.append((s, n, d["E"], d["dE"]))
rows = sorted(rows)
fig, ax = plt.subplots(figsize=(7.2, 4.4))
L, N = 8, 64
for n, c, lab in ((0, BLUE, "Paar-Windung n = 0"), (1, ORANGE, "Paar-Windung n = 1")):
    r = np.array([(s, E, dE) for s, nn, E, dE in rows if nn == n])
    ax.errorbar(r[:, 0], r[:, 1], yerr=r[:, 2], lw=0, marker="o", ms=6, mec="white", color=c, elinewidth=1, label=lab)
E0 = np.mean([E for s, nn, E, dE in rows if s in (0.0, 0.05) and nn == 0])
ss = np.linspace(0, 0.5, 200)
for rho, ls, lab in ((0.14, "-", r"$E_0 + 2N\rho A^2$, $\rho = 0.14$"), (0.164, ":", r"dto. mit $\rho_a = 0.164$ (Gradient)")):
    ax.plot(ss, E0 + 2 * N * rho * (2 * np.pi * ss / L) ** 2, color=BLUE, lw=1.1, ls=ls)
    ax.plot(ss, E0 + 2 * N * rho * (2 * np.pi * (ss - 0.5) / L) ** 2, color=ORANGE, lw=1.1, ls=ls, label=lab)
ax.axvline(0.25, color=GRID, lw=1, zorder=0); ax.text(0.252, ax.get_ylim()[0] if False else -163.2, r"$\theta=\pi/2$", fontsize=8.5, color=TXT2)
ax.set_xlabel(r"Twist $\theta_x/2\pi$  (Elektronenphase $A = \theta_x/L$ pro Bindung)"); ax.set_ylabel(r"$E$ (8×8, $U=-4$, 28+28)")
ax.set_ylim(-166.7, -161.7); ax.grid(axis="y", color=GRID, lw=0.6); ax.legend(frameon=False, fontsize=8.5, loc="upper center", ncol=2)
ax.set_title("Positivkontrolle: zwei Zweige, Kreuzung bei π/2 → Periode h/2e", fontsize=10, loc="left", color=TXT)
fig.tight_layout(); fig.savefig(os.path.join(OUT, "vafqmc_positivkontrolle.png")); plt.close(fig)
print("written", OUT)
