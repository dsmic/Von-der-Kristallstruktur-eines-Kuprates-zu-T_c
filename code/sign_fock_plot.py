"""Figure for code/sign_fock.py: data/sign_fock.jsonl -> data/sign_fock.png"""
import json

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

rs = [json.loads(l) for l in open("data/sign_fock.jsonl")]
gs = [r for r in rs if r["kind"] == "gs"]
sg = [r for r in rs if r["kind"] == "sign"]
col = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]

fig, ax = plt.subplots(1, 2, figsize=(11, 4.3))
for k, N in enumerate(sorted({r["Nu"] for r in gs})):
    s = sorted([r for r in gs if r["Nu"] == N and r["U"] < 0], key=lambda r: -r["U"])
    x = [-r["U"] for r in s]; y = [max(r["Delta"], 1e-12) for r in s]
    if N == 1:
        ax[0].plot([], [], " ", label=r"$1{+}1$: $\Delta = 0$ exactly (no like-spin exchange)")
        continue
    ax[0].plot(x, y, marker="o", ms=6, lw=2, color=col[k], label=f"{N}+{N}  (n={2 * N / 16:.3f})")
Ug = np.array([8, 32.0])
ax[0].plot(Ug, 0.54 * (Ug / 8) ** -3, color="0.5", ls=":", lw=1.2, label=r"$\propto t^4/|U|^3$")
ax[0].set_xscale("log"); ax[0].set_yscale("log")
ax[0].set_xlabel(r"$|U|/t$"); ax[0].set_ylabel(r"$\Delta = E_0(H) - E_0(|H|)$")
ax[0].set_title("4x4, Fock basis: ground-state frustration cost", fontsize=10)
ax[0].legend(fontsize=8, frameon=False)

for k, U in enumerate(sorted({r["U"] for r in sg}, reverse=True)):
    s = sorted([r for r in sg if r["U"] == U], key=lambda r: r["beta"])
    ax[1].plot([r["beta"] for r in s], [r["sign"] for r in s], marker="o", ms=6, lw=2, color=col[k],
               label=f"world lines, U={U:g}")
ax[1].axhline(1.0, color="0.2", lw=1.5, ls="--", label="DQMC (density HS), any U<0: sign = 1")
ax[1].set_yscale("log"); ax[1].set_xlabel(r"$\beta t$")
ax[1].set_ylabel(r"$\langle \mathrm{sign}\rangle = Z(H)/Z(|H|)$")
ax[1].set_title("4x4, 2+2 fermions: average sign", fontsize=10)
ax[1].legend(fontsize=8, frameon=False)
for a in ax:
    a.grid(color="0.92", lw=0.6, which="both"); a.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig("data/sign_fock.png", dpi=130)
print("figure: data/sign_fock.png")
