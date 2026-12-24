"""Figure: VAFQMC (three projection times) and NQS against exact diagonalisation on 4x4, 7+7 electrons (doping 1/8), U = 8, for the Xu and the Hg hoppings and several boundaries.
Open symbols: parameters trained at the periodic boundary and transferred; filled: retrained at every twist.
Data: code/ref/check44.json (from data/ed/hg44, data/nqs/i9_hg44, box_hg44). Usage: python code/fig_check44.py -> notes/fig/check44.png"""
import os, json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."); D = json.load(open(os.path.join(ROOT, "code", "ref", "check44.json")))
TXT, TXT2, GRID, VIOLET = "#1f1f1f", "#6b6b6b", "#e6e6e6", "#6a4ce2"; TAU = (("0.25", "#9cc4f2", "o"), ("0.5", "#257de0", "s"), ("1.0", "#0b3d78", "^"))   # one hue, light to dark: projection time
plt.rcParams.update({"font.size": 10, "axes.edgecolor": TXT2, "axes.labelcolor": TXT, "xtick.color": TXT2, "ytick.color": TXT2, "axes.spines.top": False, "axes.spines.right": False,
                     "savefig.dpi": 160, "figure.facecolor": "white"})
fig, ax = plt.subplots(2, 3, figsize=(13.4, 7.6), gridspec_kw={"wspace": .27, "hspace": .42, "width_ratios": [1.15, 1.15, 1]})
for i, (s, name) in enumerate((("xu", "Xu-Hüpfterme"), ("hg", "Hg-Hüpfterme"))):
    K = [k for k in D if k.startswith(s)]; lab = ["period." if k.endswith("PBC") else k.split()[1].replace("0.", ".").replace("_", "\n") for k in K]; x = np.arange(len(K)); a, b, c = ax[i]; q = D["nqs " + s]
    pc = lambda k, E: (E - D[k]["E"]) / abs(D[k]["E"]) * 100
    for j, (t, col, mk) in enumerate(TAU):
        o = (j - 1) * .2
        for n, k in enumerate(K):
            old = D[k]["tau"][t]; new = D[k].get("retrained", {}).get(t, old); w = .045 if new is not old else 0
            for h, f in ((a, lambda v: (pc(k, v["E"]), v["dE"] / abs(D[k]["E"]) * 100)), (b, lambda v: (v["rho"], v["drho"]))):
                if w: h.errorbar(n + o - w, f(old)[0], f(old)[1], fmt=mk, mfc="white", color=col, ms=6, lw=1.2)
                h.errorbar(n + o + w, f(new)[0], f(new)[1], fmt=mk, color=col, ms=7, lw=1.4, label=f"VAFQMC, $\\tau={t}$" if h is a and n == 0 else None)
    a.plot(0.42, pc(K[0], q["E"]), "P", color=VIOLET, ms=8, label="NQS"); b.plot(0.42, D[K[0]]["rho"] * q["rho_A01"] / q["exact_A01"], "P", color=VIOLET, ms=8)
    b.hlines([D[k]["rho"] for k in K], x - .4, x + .4, color=TXT, lw=2.2, zorder=1, label="exakt"); a.axhline(0, color=TXT, lw=2.2, zorder=1)
    for k in K:
        p = np.array([(pc(k, v["E"]), v["rho"] - D[k]["rho"]) for v in (D[k].get("retrained", D[k]["tau"])[t] for t, *_ in TAU)]); c.plot(p[:, 0], p[:, 1], "-", color="#b9b9b9", lw=1.2, zorder=1)
        for (u, v), (_, col, mk) in zip(p, TAU): c.plot(u, v, mk, color=col, ms=7, zorder=2)
    c.plot(pc(K[0], q["E"]), D[K[0]]["rho"] * (q["rho_A01"] / q["exact_A01"] - 1), "P", color=VIOLET, ms=8, zorder=2); c.plot(0, 0, "D", color=TXT, ms=8, zorder=3)
    for h in (a, b): h.set_xticks(x); h.set_xticklabels(lab, fontsize=9); h.set_xlim(-.5, len(K) - .45); h.grid(axis="y", color=GRID, lw=.7); h.set_axisbelow(True)
    a.set_ylabel("Energie über exakt (%)"); b.set_ylabel(r"lokale Steifigkeit $\rho/t$"); c.set_ylabel(r"$\rho-\rho_\mathrm{exakt}$ ($t$)"); c.set_xlabel("Energie über exakt (%)"); c.grid(color=GRID, lw=.7); c.set_axisbelow(True); c.axhline(0, color=TXT2, lw=1)
    a.set_ylim(-.15, 2.75); b.set_ylim(0, .135 if s == "xu" else .235); c.set_xlim(-.15, 1.75); c.set_ylim(-.02, .068)
    a.set_title(f"{name}: Energie", fontsize=11, color=TXT, loc="left"); b.set_title("Steifigkeit", fontsize=11, color=TXT, loc="left"); c.set_title("Fehler gegeneinander (nachtrainiert)", fontsize=11, color=TXT, loc="left")
ax[0, 0].plot([], [], "o", mfc="white", color=TXT2, ms=6, label="offen: Parameter vom period. Rand")
h, l = ax[0, 0].get_legend_handles_labels(); h2, l2 = ax[0, 1].get_legend_handles_labels(); fig.legend(h + h2, l + l2, loc="upper center", ncol=6, frameon=False, fontsize=10, bbox_to_anchor=(.5, .975))
fig.savefig(os.path.join(ROOT, "notes", "fig", "check44.png"), bbox_inches="tight")
