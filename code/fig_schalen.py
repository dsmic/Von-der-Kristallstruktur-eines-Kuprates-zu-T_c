"""Figures for notes/tutorial_schaleneffekt.md (free fermions / BCS on finite Hubbard clusters, t' = 0).
Usage: python code/fig_schalen.py  -> notes/fig/schalen_*.png"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm, LinearSegmentedColormap

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "notes", "fig")
os.makedirs(OUT, exist_ok=True)
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
GRAY, TXT, TXT2, GRID = "#c8c8c8", "#1f1f1f", "#6b6b6b", "#e6e6e6"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": TXT2, "axes.labelcolor": TXT, "xtick.color": TXT2, "ytick.color": TXT2,
                     "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 160, "figure.facecolor": "white"})
DIV = LinearSegmentedColormap.from_list("div", [BLUE, "#efefef", "#ec4647"])


def kgrid(L, sx=0.0, sy=0.0):
    kx = 2 * np.pi * (np.arange(L) + sx) / L; ky = 2 * np.pi * (np.arange(L) + sy) / L
    KX, KY = np.meshgrid(kx, ky, indexing="ij")
    KX = np.where(KX > np.pi, KX - 2 * np.pi, KX); KY = np.where(KY > np.pi, KY - 2 * np.pi, KY)
    return KX.ravel(), KY.ravel()


eps = lambda kx, ky: -2 * (np.cos(kx) + np.cos(ky))
gd = lambda kx, ky: 2 * (np.cos(kx) - np.cos(ky))          # d-wave form factor of D_ij (+1 x bonds, -1 y bonds)
BC = {"PBC": (0.0, 0.0), "APBC-x": (0.5, 0.0), "APBC-xy": (0.5, 0.5)}

# ---------- Fig 1: k-points, occupation, shell (12x12, PBC 60/spin vs APBC-x 58/spin) ----------
fig, axs = plt.subplots(1, 2, figsize=(9.2, 4.6))
for ax, (bc, Nsp) in zip(axs, (("PBC", 60), ("APBC-x", 58))):
    kx, ky = kgrid(12, *BC[bc]); e = eps(kx, ky); order = np.argsort(e, kind="stable"); es = e[order]
    eF = es[Nsp - 1]; below = e < eF - 1e-9; shell = np.abs(e - eF) < 1e-9
    closed = shell.sum() == Nsp - below.sum()
    nxt = np.abs(e - es[Nsp]) < 1e-9 if closed else np.zeros_like(shell)
    occ = below | (shell if closed else False)
    t = np.linspace(-np.pi, np.pi, 400); X, Y = np.meshgrid(t, t)
    ax.contour(X, Y, eps(X, Y), levels=[eF], colors=[TXT2], linewidths=1.0, linestyles="--")
    ax.scatter(kx[~occ & ~shell & ~nxt], ky[~occ & ~shell & ~nxt], s=22, facecolor="white", edgecolor=GRAY, lw=1.0, zorder=2)
    ax.scatter(kx[occ], ky[occ], s=26, color=BLUE, edgecolor="white", lw=0.8, zorder=3)
    if closed:
        ax.scatter(kx[nxt], ky[nxt], s=46, facecolor="white", edgecolor=ORANGE, lw=2.0, zorder=4)
        ttl = f"{bc}, {Nsp} pro Spin: geschlossen\nLücke zum nächsten Niveau {es[Nsp] - es[Nsp - 1]:.3f} t"
    else:
        ax.scatter(kx[shell], ky[shell], s=58, color=ORANGE, edgecolor="white", lw=0.8, zorder=4)
        ttl = f"{bc}, {Nsp} pro Spin: offen\n{Nsp - below.sum()} Elektronen auf {shell.sum()} entartete Zustände"
    ax.set_title(ttl, fontsize=10, color=TXT, loc="left")
    ax.set_aspect("equal"); ax.set_xlim(-3.45, 3.45); ax.set_ylim(-3.45, 3.45)
    ax.set_xticks([-np.pi, 0, np.pi]); ax.set_xticklabels(["-π", "0", "π"]); ax.set_yticks([-np.pi, 0, np.pi]); ax.set_yticklabels(["-π", "0", "π"])
    ax.set_xlabel("$k_x$"); ax.set_ylabel("$k_y$")
from matplotlib.lines import Line2D
h = [Line2D([], [], marker="o", ls="", color=BLUE, mec="white", ms=6, label="besetzt"),
     Line2D([], [], marker="o", ls="", color=ORANGE, mec="white", ms=8, label="Schale (teilweise besetzt)"),
     Line2D([], [], marker="o", ls="", mfc="white", mec=ORANGE, mew=2, ms=7, label="erstes leeres Niveau"),
     Line2D([], [], marker="o", ls="", mfc="white", mec=GRAY, ms=5, label="leer"),
     Line2D([], [], ls="--", color=TXT2, label="Fermi-Linie (Kontinuum)")]
fig.legend(handles=h, loc="lower center", ncol=5, frameon=False, fontsize=8.5)
fig.tight_layout(rect=(0, 0.07, 1, 1)); fig.savefig(os.path.join(OUT, "schalen_kpunkte.png")); plt.close(fig)

# ---------- Fig 2: level gap e[N] - e[N-1] vs N per spin (12x12, t' = 0) ----------
fig, axs = plt.subplots(3, 1, figsize=(8.6, 5.6), sharex=True)
Ns = np.arange(40, 81)
for ax, bc in zip(axs, BC):
    e = np.sort(eps(*kgrid(12, *BC[bc])))
    gap = np.array([e[n] - e[n - 1] for n in Ns])
    ax.vlines(Ns, 0, gap, color=BLUE, lw=2)
    ax.scatter(Ns[gap > 1e-9], gap[gap > 1e-9], s=14, color=BLUE, zorder=3)
    ax.axvspan(56.5, 63.5, color=GRID, zorder=0)
    for n, g in zip(Ns, gap):
        if g > 1e-9 and 54 <= n <= 66: ax.annotate(f"{n}: {g:.3f}", (n, g), xytext=(3, 2), textcoords="offset points", fontsize=8, color=TXT)
    ax.set_ylabel("Lücke [t]"); ax.set_ylim(0, 0.62); ax.set_title(bc, fontsize=10, color=TXT, loc="left", pad=2)
    ax.grid(axis="y", color=GRID, lw=0.6)
axs[-1].set_xlabel("Elektronen pro Spin N (12x12, t' = 0); grau: n ≈ 0.79-0.88")
fig.tight_layout(); fig.savefig(os.path.join(OUT, "schalen_luecken.png")); plt.close(fig)


# ---------- BCS helpers (grand canonical, mu fixed by <N> = 2 Nsp) ----------
def bcs(kx, ky, Nsp, D0):
    e = eps(kx, ky); Dk = D0 * gd(kx, ky)
    def n_of(mu):
        xi = e - mu; E = np.sqrt(xi ** 2 + Dk ** 2) + 1e-300
        return np.sum(0.5 * (1 - xi / E))
    lo, hi = -4.5, 4.5
    for _ in range(70):
        m = 0.5 * (lo + hi); (lo, hi) = (m, hi) if n_of(m) < Nsp else (lo, m)
    xi = e - m; E = np.sqrt(xi ** 2 + Dk ** 2) + 1e-300
    return Dk / (2 * E), m          # u_k v_k (signed, d-wave), mu


def phi_d(kx, ky, Nsp, D0):        # d-wave pair amplitude per site (1/N) sum_k g_k u_k v_k / 2
    uv, _ = bcs(kx, ky, Nsp, D0)
    return np.sum(0.5 * gd(kx, ky) * uv) / len(kx)


# ---------- Fig 3: pair amplitude vs Delta0: open shell, closed shell, large lattice ----------
D0s = np.logspace(-4, np.log10(0.5), 60)
cases = [("12x12 PBC, 60/Spin (offen)", kgrid(12), 60, ORANGE),
         ("12x12 APBC-x, 58/Spin (geschlossen, Lücke 0.068)", kgrid(12, 0.5, 0.0), 58, BLUE)]
Lb = 400; kb = kgrid(Lb, 0.5, 0.0); Nb = int(round(58 / 144 * Lb * Lb))
fig, ax = plt.subplots(figsize=(7.4, 4.6))
for lab, (kx, ky), Nsp, col in cases:
    ax.loglog(D0s, [phi_d(kx, ky, Nsp, d) for d in D0s], color=col, lw=2, label=lab)
ax.loglog(D0s, [phi_d(*kb, Nb, d) for d in D0s], color=TXT2, lw=2, ls="--", label=f"{Lb}x{Lb} (praktisch Kontinuum), gleiche Füllung")
ax.set_xlabel(r"$\Delta_0$ des BCS-Zustands [t]   ($\Delta_k = 2\Delta_0(\cos k_x - \cos k_y)$)")
ax.set_ylabel("d-Wellen-Paaramplitude pro Platz")
ax.grid(color=GRID, lw=0.6, which="major"); ax.legend(frameon=False, fontsize=8.5, loc="lower right")
fig.tight_layout(); fig.savefig(os.path.join(OUT, "schalen_paaramplitude.png")); plt.close(fig)

# ---------- Fig 4: p(k) = u_k v_k on the k grid for tiny and large Delta0 ----------
fig, axs = plt.subplots(2, 2, figsize=(8.0, 7.6))
for j, D0 in enumerate((0.005, 0.15)):
    for i, (lab, (kx, ky), Nsp, _) in enumerate(cases):
        ax = axs[j, i]; uv, mu = bcs(kx, ky, Nsp, D0)
        vm = 0.5
        sc = ax.scatter(kx, ky, c=uv, cmap=DIV, norm=TwoSlopeNorm(0, -vm, vm), s=70, edgecolor="white", lw=0.5)
        ax.set_aspect("equal"); ax.set_xlim(-3.45, 3.45); ax.set_ylim(-3.45, 3.45)
        ax.set_xticks([-np.pi, 0, np.pi]); ax.set_xticklabels(["-π", "0", "π"]); ax.set_yticks([-np.pi, 0, np.pi]); ax.set_yticklabels(["-π", "0", "π"])
        ax.set_title(f"{lab.split(' (')[0]}, {'offen' if i == 0 else 'geschlossen'}\n$\\Delta_0$ = {D0}:  max $|u_k v_k|$ = {np.abs(uv).max():.2f}", fontsize=9.5, loc="left", color=TXT)
cb = fig.colorbar(sc, ax=axs, shrink=0.6, pad=0.03); cb.set_label("$u_k v_k$  (Paaramplitude im k-Raum, d-Vorzeichen)")
fig.savefig(os.path.join(OUT, "schalen_pk.png"), bbox_inches="tight"); plt.close(fig)
print("written to", os.path.abspath(OUT))
