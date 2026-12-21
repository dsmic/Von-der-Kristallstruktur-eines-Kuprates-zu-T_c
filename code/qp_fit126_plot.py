"""Figures for the 12x6 Hg quasiparticle fits (see qp_fit126.py): data vs free energy with model curves (C4 BCS and nematic),
residuals, chi2 profile in Delta0. Output notes/abb/qp_fit126.pdf. Run from the repo root."""
import json, numpy as np, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from scipy.optimize import least_squares

E0, dE0 = -58.42313471626434, 0.0043
S = [("rem12", -1.061, 1.366, -1), ("rem13", -0.930, 1.866, -1), ("add31", -0.460, -0.5, 1), ("add22", 0.170, 1.0, 1),
     ("rem21", -1.45, 0.0, -1), ("rem03", -1.48, 2.0, -1), ("rem60", -1.48, -2.0, -1), ("rem50", -1.466, -1.866, -1),
     ("add41", 0.170, -1.0, 1), ("add23", 0.44, 1.5, 1)]
lab, ef, g, s, y, e = [], [], [], [], [], []
for t, f, gg, ss in S:
    d = json.load(open(f"data/nqs/box/q126h_{t}.json"))
    lab.append(t); ef.append(f); g.append(gg); s.append(ss)
    y.append(E0 - d["E"] if ss < 0 else d["E"] - E0); e.append(np.hypot(d["dE"], dE0))
ef, g, s, y, e = map(np.array, (ef, g, s, y, e))
es = np.hypot(e, 0.02)


def mod(p, ef, g, s):   # mu, Z, mu0, D, eta
    mu, Z, mu0, D, eta = p
    return mu + s * np.sqrt((Z * (ef - mu0) + eta * g) ** 2 + (D * g / 2) ** 2)


rc = least_squares(lambda p: (mod([*p, 0.0], ef, g, s) - y) / e, [1.99, 0.59, -0.41, 0.185]); pc = [*rc.x, 0.0]
rn = least_squares(lambda p: (mod(p, ef, g, s) - y) / e, [1.99, 0.55, -0.45, 0.05, -0.05]); pn = rn.x
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
GC = {-2: "#b2182b", -1: "#ef8a62", 0: "#636363", 1: "#67a9cf", 2: "#2166ac"}   # diverging: g < 0 red, g > 0 blue, 0 gray
gcol = lambda v: plt.cm.RdBu((v + 2.2) / 4.4)
xf = np.linspace(-1.7, 0.7, 400)
OFF = {"rem12": (8, -14), "rem13": (8, -12), "add31": (8, -4), "add22": (8, -12), "rem21": (14, -14), "rem03": (-40, -10),
       "rem60": (-42, 6), "rem50": (14, 4), "add41": (-34, 6), "add23": (6, 6)}

with PdfPages("notes/abb/qp_fit126.pdf") as pdf:
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.6), sharey=True)
    for ax, p, ttl, chi in ((axs[0], pc, "C4-BCS-Fit (ohne Anisotropie)", (rc.fun ** 2).sum()),
                            (axs[1], pn, "mit nematischem Term η·g", (rn.fun ** 2).sum())):
        for gv in (-2, -1, 0, 1, 2):
            for ss in (-1, 1):   # removal branch drawn for eps_free < mu0 + 0.4, addition for > mu0 - 0.4
                m = xf < p[2] + 0.4 if ss < 0 else xf > p[2] - 0.4
                ax.plot(xf[m], mod(p, xf[m], gv * np.ones(m.sum()), ss), color=gcol(gv), lw=1.2, alpha=0.8,
                        label=f"Modell g = {gv:+d}" if ss == 1 else None)
        for i in range(len(y)):
            ax.errorbar(ef[i], y[i], yerr=e[i], fmt="o", ms=7, color=gcol(g[i]), mec="k", mew=0.6, capsize=2, zorder=3)
            ax.annotate(lab[i], (ef[i], y[i]), xytext=OFF[lab[i]], textcoords="offset points", fontsize=7.5,
                        arrowprops=dict(arrowstyle="-", lw=0.4, color="0.4"))
        ax.set_title(f"{ttl}\nΔ0 = {abs(p[3]):.3f} t, η = {p[4]:+.3f}, χ²/dof = {chi:.0f}/{len(y) - (4 if p is pc else 5)}", fontsize=10)
        ax.set_xlabel("ε_frei (t)"); ax.grid(alpha=0.25); ax.set_xlim(-1.7, 0.7)
    axs[0].set_ylabel("ε_NQS = E(N) − E(N−1) bzw. E(N+1) − E(N)  (t)")
    axs[1].legend(fontsize=7.5, loc="upper left", frameon=False)
    fig.suptitle("Quasiteilchen 12×6 Hg, U = 8 (Punkte: Farbe = d-Faktor g = cos kx − cos ky; Fehler nur Statistik)", fontsize=10)
    fig.tight_layout(); pdf.savefig(fig); plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 3.8))
    x = np.arange(len(y)); w = 0.38
    ax.bar(x - w / 2, rc.fun, w, color="#9e9e9e", label="C4-BCS")
    ax.bar(x + w / 2, rn.fun, w, color="#2166ac", label="nematisch")
    ax.axhline(0, color="k", lw=0.8); [ax.axhline(v, color="k", lw=0.5, ls=":") for v in (-3, 3)]
    ax.set_xticks(x, [f"{l}\ng {gg:+.1f}" for l, gg in zip(lab, g)], fontsize=8)
    ax.set_ylabel("Residuum (σ, nur Statistik)"); ax.legend(frameon=False)
    ax.set_title("Residuen: x↔y-Partner rem03/rem60 und add22/add41 erzwingen die Anisotropie", fontsize=10)
    fig.tight_layout(); pdf.savefig(fig); plt.close(fig)

    fig, axs = plt.subplots(1, 2, figsize=(11, 4))
    Ds = np.linspace(0, 0.4, 41); prof = {}
    for nem in (False, True):
        c = []
        for D in Ds:
            f = (lambda q: (mod([*q[:3], D, q[3]], ef, g, s) - y) / es) if nem else (lambda q: (mod([*q, D, 0.0], ef, g, s) - y) / es)
            c.append((least_squares(f, [1.99, 0.55, -0.45, -0.05] if nem else [1.99, 0.55, -0.45]).fun ** 2).sum())
        prof[nem] = np.array(c)
    for ax, nem, ttl in ((axs[0], False, "C4-BCS"), (axs[1], True, "nematisch")):
        c = prof[nem]; ax.plot(Ds, c - c.min(), color="#2166ac", lw=2)
        ax.axhline(1, color="k", lw=0.6, ls=":"); ax.axhline(4, color="k", lw=0.6, ls="--")
        ax.set_ylim(0, 40); ax.set_xlim(0, 0.4)
        ax.axvline(0.185, color="#b2182b", lw=1); ax.text(0.19, 0.92, "alter 4-Punkt-Wert 0.185", color="#b2182b", fontsize=8, transform=ax.get_xaxis_transform())
        ax.text(0.005, 4.5, "Δχ² = 4", fontsize=8); ax.text(0.005, 1.5, "Δχ² = 1", fontsize=8)
        ax.set_xlabel("Δ0 (t)"); ax.set_ylabel("Δχ²"); ax.grid(alpha=0.25)
        ax.set_title(f"χ²-Profil {ttl}\n(Fehler inkl. 0.02 t systematisch, χ²_min = {c.min():.1f} bei 6 bzw. 5 dof)", fontsize=10)
    fig.tight_layout(); pdf.savefig(fig); plt.close(fig)
print("notes/abb/qp_fit126.pdf")
