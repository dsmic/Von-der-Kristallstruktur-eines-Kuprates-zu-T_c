"""Sector-resolved E_m(theta) for 4x4 5/5 (ED U=8, U=-4 from data/ed/ed_flux_k.jsonl; U=0 exact, fine grid)."""
import itertools, json, math, sys
import numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
sys.path.insert(0, "code"); from ed_flux import basis, hop_matrices
R = {}
for l in open("data/ed/ed_flux_k.jsonl"):
    d = json.loads(l); R[(d["U"], round(4 * d["A"] / math.pi, 3), d["m"])] = d["E0"]
ths = [0, .25, .5, .75, 1, 1.25, 1.5, 1.75, 2]
def get(U, t, m):   # theta = 2 pi equals theta = 0 with m -> m + N = m + 2 (mod 4)
    return R[(U, 0, (m + 2) % 4)] if t == 2 else R[(U, t, m)]
# U = 0 on a fine grid, same conventions as code/flux_k_u0.py
s1 = basis(16, 1); X, Y = hop_matrices(4, 4, s1); Tm = np.zeros((16, 16))
for k, s in enumerate(s1):
    i = int(s).bit_length() - 1; j = (i % 4 + 1) % 4 + 4 * (i // 4); Tm[list(s1).index(1 << j), k] = 1
w, V = np.linalg.eig(Tm); Qs = [np.linalg.qr(V[:, np.isclose(w, np.exp(2j * np.pi * q / 4))])[0] for q in range(4)]
tf = np.linspace(0, 2, 161); E0f = np.zeros((len(tf), 4))
combs = np.array(list(itertools.combinations(range(16), 5)))
for a, t in enumerate(tf):
    A = t * np.pi / 4; h = (-(np.exp(1j * A) * X + np.exp(-1j * A) * X.T) - (Y + Y.T)).toarray()
    ev = np.concatenate([np.linalg.eigvalsh(Q.conj().T @ h @ Q) for Q in Qs]); qq = np.repeat(np.arange(4), 4)
    e = ev[combs].sum(1); q = qq[combs].sum(1) % 4; best = [e[q == k].min() for k in range(4)]
    E0f[a] = [min(best[mu] + best[(m - mu) % 4] for mu in range(4)) for m in range(4)]
cols = ["#2a6fdb", "#e8a33d", "#1c7c54", "#d9480f"]
fig, axs = plt.subplots(1, 3, figsize=(15, 4.6), sharey=False)
for ax, (U, lab) in zip(axs, ((0.0, "U=0 (Metall)"), (8.0, "U=8"), (-4.0, "U=−4 (gepaart)"))):
    if U == 0:
        ref = E0f[0, 0]
        for m in range(4): ax.plot(tf, E0f[:, m] - ref, color=cols[m], lw=2.2 if m == 3 else 1.6, label=f"m={m}")
        env = E0f.min(1) - ref
    else:
        ref = get(U, 0, 0)
        for m in range(4):
            ax.plot(ths, [get(U, t, m) - ref for t in ths], "-o", color=cols[m], lw=2.2 if m == 3 else 1.6, ms=5, label=f"m={m}")
        env = None
    ax.axvline(1, color="#9aa0a6", lw=0.8, ls=":")
    ax.set_title(lab); ax.set_xlabel("θ/π  (Fluss durchs Loch, θ = 4A)"); ax.set_xlim(0, 2); ax.grid(alpha=.3)
    ax.set_ylim(-0.1, 2.6 if U == 0 else 1.35)
axs[0].set_ylabel("E_m(θ) − E_0(0)  [t]"); axs[2].legend(frameon=False, title=r"Sektor $T_x=e^{i\pi m/2}$", fontsize=9)
fig.suptitle("4×4, 5↑5↓: Zweige pro Impulssektor (ED). Gepaart: Sektor m=3 ist eine um π verschobene Kopie des m=0-Zweigs", fontsize=11)
fig.tight_layout(); fig.savefig("plots/flux_k_44n5.png", dpi=120)
for U in (8.0, -4.0):
    print(U, "offset pi-branch", get(U, 1, 3) - get(U, 0, 0), "m0 at pi", get(U, 1, 0) - get(U, 0, 0),
          "curv m0", get(U, .25, 0) - get(U, 0, 0), "curv m3", get(U, .75, 3) - get(U, 1, 3))
print("U0 m3 at pi", E0f[80, 3] - E0f[0, 0], "m0", E0f[80, 0] - E0f[0, 0])
