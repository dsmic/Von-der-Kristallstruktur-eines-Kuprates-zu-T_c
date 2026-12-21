"""Counterpart of the rho_s-jump figure of the hard-core boson tutorial (~/tmp/3D-Bosons/notes/fig2d_Tkt_rho.png).

Left:  helicity modulus rho_s0 = (<-k_x> - Lambda_xx(q=0))/4 vs T for L = 8..16, with 2T/pi
       (rho_s0 is the uniform-twist stiffness = counterpart of the SSE winding-number estimator).
Right: pi rho_s0 / (2T) vs L at the three temperatures where L=16 exists, with the Weber-Minnhagen
       form 1 + 1/(2 ln L + C) expected exactly at T_KT (band C = 0..20).
Input data/stage2b/combined.jsonl (code/stage2b_ana.py) -> data/stage2b/kt_fig.png
"""
import json

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

rs = [json.loads(l) for l in open("data/stage2b/combined.jsonl")]
Ls = sorted({r["L"] for r in rs})
blue = {8: "#86b6ef", 10: "#3987e5", 12: "#1c5cab", 16: "#104281"}       # ordinal ramp, small -> large L
orng = ["#a8411a", "#eb6834", "#f4a37f"]                                  # ordinal, low -> high T
ink, muted = "#2b2b2b", "#8a8a85"

fig, ax = plt.subplots(1, 2, figsize=(11, 4.4))
a = ax[0]
for L in Ls:
    s = sorted([r for r in rs if r["L"] == L and 0.11 < r["T"] < 0.16], key=lambda r: r["T"])
    a.errorbar([r["T"] for r in s], [r["rho_s0"] for r in s], [r["drho_s0"] for r in s], color=blue[L],
               marker="o", ms=5, lw=2, capsize=0, label=f"L = {L}" + ("  (8 Replikas)" if L == 16 else ""))
Tg = np.linspace(0.11, 0.155, 2)
a.plot(Tg, 2 * Tg / np.pi, ls="--", color=muted, lw=1.5, label="2T/π (universeller Sprung)")
a.axvspan(0.131, 0.135, color="0.85", lw=0, zorder=0)
a.text(0.133, 0.122, "Fontenele\n0,133(2)", ha="center", va="top", fontsize=8, color=muted)
a.set_xlabel("T / t"); a.set_ylabel(r"$\rho_s$ (q = 0, Twist-Steifigkeit)")
a.set_title("U = −4, n = 0,5: Suprafluiddichte", fontsize=11)
a.legend(fontsize=8.5, frameon=False, loc="lower left")

a = ax[1]
T16 = sorted({round(r["T"], 4) for r in rs if r["L"] == 16})
Lg = np.linspace(7, 70, 200)
a.fill_between(Lg, 1 + 1 / (2 * np.log(Lg) + 20), 1 + 1 / (2 * np.log(Lg) + 0), color="0.88", lw=0,
               label="KT bei $T_{KT}$: 1 + 1/(2 ln L + C), C = 0…20")
a.axhline(1, color=muted, lw=1, ls="--")
for k, T in enumerate(T16):
    s = sorted([r for r in rs if abs(r["T"] - T) < 1e-3], key=lambda r: r["L"])
    f = np.pi / (2 * T)
    a.errorbar([r["L"] for r in s], [r["rho_s0"] * f for r in s], [r["drho_s0"] * f for r in s],
               color=orng[k], marker="o", ms=6, lw=2, capsize=0, label=f"T = {T:.3f}")
a.set_xscale("log"); a.set_xticks([8, 10, 12, 16, 32, 64]); a.set_xticklabels(["8", "10", "12", "16", "32", "64"])
a.minorticks_off(); a.set_xlim(7, 70)
a.set_xlabel("L"); a.set_ylabel(r"$\pi\rho_s / (2T)$")
a.set_title("Weber–Minnhagen-Sicht: bisher nur L = 8…16", fontsize=11)
a.legend(fontsize=8.5, frameon=False, loc="upper right")
for a in ax:
    a.grid(color="0.92", lw=0.6); a.spines[["top", "right"]].set_visible(False)
    a.tick_params(colors=ink)
fig.tight_layout()
fig.savefig("data/stage2b/kt_fig.png", dpi=130)
print("figure: data/stage2b/kt_fig.png")
