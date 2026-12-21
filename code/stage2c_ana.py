"""Stage 2c analysis: low-T stiffness (beta = 8.7, 10 incl. L=16), Weber-Minnhagen fits, rho_s(T->0), factor c.

Input: data/stage2b/combined.jsonl (code/stage2b_ana.py) + the L=16 replica folders (for robust medians).
Output: printed tables, data/stage2b/stage2c.json, data/stage2b/stage2c.png
Usage: python code/stage2c_ana.py
"""
import glob
import json
import os
import re
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from smoqy_read import observables  # noqa: E402

rs = [json.loads(l) for l in open("data/stage2b/combined.jsonl")]
Ls = sorted({r["L"] for r in rs})
rng = np.random.default_rng(1)

# --- L=16: replica mean vs median (heavy-tailed current correlator) -------------------------------
rep = {}
for f in sorted(glob.glob("data/stage2b/ahm_*L16x16_*")):
    b = float(re.search(r"_b([\d.]+)_", f)[1])
    o = observables(f)
    rep.setdefault(b, []).append((o["rho_s0"][0], o["rho_s"][0]))
med = {}
print("L=16 replicas: mean +- spread/sqrt(R)   median [bootstrap 68%]")
for b in sorted(rep):
    a = np.array(rep[b]); out = []
    for j, lab in ((0, "q=0  "), (1, "q_min")):
        v = a[:, j]
        boot = np.median(v[rng.integers(0, len(v), (4000, len(v)))], axis=1)
        lo, hi = np.percentile(boot, [16, 84])
        out.append((float(np.median(v)), float((hi - lo) / 2)))
        print(f"  T={1 / b:.4f} {lab}: {v.mean():.4f} +- {v.std(ddof=1) / np.sqrt(len(v)):.4f}   "
              f"{np.median(v):.4f} [{lo:.4f}, {hi:.4f}]")
    med[round(1 / b, 4)] = out

# --- Weber-Minnhagen: pi rho/(2T) = A (1 + 1/(2 ln L + C)), A=1 at T_KT -----------------------------
print("\nWeber-Minnhagen fits over L = 8,10,12,16 (A=1, C free; and A, C free)")
Cg = np.linspace(-3, 200, 20000)
wm = {}
for T in sorted({round(r["T"], 4) for r in rs if r["L"] == 16}):
    s = sorted([r for r in rs if abs(r["T"] - T) < 1e-3], key=lambda r: r["L"])
    L = np.array([r["L"] for r in s], float); f = np.pi / (2 * T)
    res = {}
    for k in ("rho_s0", "rho_s"):
        y = np.array([r[k] for r in s]) * f; dy = np.array([r["d" + k] for r in s]) * f
        g = 1 / (2 * np.log(L)[None, :] + Cg[:, None])
        chi1 = (((y - 1 - g) / dy) ** 2).sum(1); i = chi1.argmin()
        # A free: for each C the optimal A is linear least squares
        m = 1 + g; A = ((y * m / dy ** 2).sum(1)) / ((m * m / dy ** 2).sum(1))
        chi2 = (((y - A[:, None] * m) / dy) ** 2).sum(1); j = chi2.argmin()
        res[k] = dict(y=y.tolist(), dy=dy.tolist(), C1=float(Cg[i]), chi1=float(chi1[i] / (len(L) - 1)),
                      A2=float(A[j]), C2=float(Cg[j]), chi2=float(chi2[j] / (len(L) - 2)))
        print(f"  T={T:.4f} {k:6s}: piRho/2T(L)={np.round(y, 3)}  A=1: C={Cg[i]:6.1f} chi2/dof={chi1[i] / 3:6.1f}"
              f"   A free: A={A[j]:.3f} C={Cg[j]:6.1f} chi2/dof={chi2[j] / 2:6.1f}")
    wm[T] = res

# --- low-T stiffness and bounds -------------------------------------------------------------------
print("\nT -> 0: rho_s at T=0.1 per L, kinetic bound <-k_x>/4")
for L in Ls:
    r = next(r for r in rs if r["L"] == L and abs(r["T"] - 0.1) < 1e-3)
    print(f"  L={L:2d}: rho_s0={r['rho_s0']:.4f}({r['drho_s0']:.4f})  rho_qmin={r['rho_s']:.4f}({r['drho_s']:.4f})"
          f"  <-k_x>/4={r['kin_x'] / 4:.4f}")
json.dump(dict(median_L16={str(k): v for k, v in med.items()}, wm={str(k): v for k, v in wm.items()}),
          open("data/stage2b/stage2c.json", "w"), indent=1)

# --- figure ---------------------------------------------------------------------------------------
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

blue = {8: "#86b6ef", 10: "#3987e5", 12: "#1c5cab", 16: "#104281"}
ink, muted, orange = "#2b2b2b", "#8a8a85", "#eb6834"
fig, ax = plt.subplots(1, 2, figsize=(11.5, 4.5))
for k, (key, lab) in enumerate((("rho_s0", "q = 0 (Twist)"), ("rho_s", r"$q_{min}$ (transversal)"))):
    a = ax[k]
    for L in Ls:
        s = sorted([r for r in rs if r["L"] == L and r["T"] < 0.19], key=lambda r: r["T"])
        a.errorbar([r["T"] for r in s], [r[key] for r in s], [r["d" + key] for r in s], color=blue[L],
                   marker="o", ms=5, lw=2 if L == 16 else 1.3, capsize=0,
                   label=f"L = {L}" + ("  (8 Replikas)" if L == 16 else ""))
    Tm = sorted(med); a.plot(Tm, [med[t][k][0] for t in Tm], ls="none", marker="D", ms=6, mfc="white",
                             mec=orange, mew=1.5, label="L = 16, Median der Replikas")
    s16 = [r for r in rs if r["L"] == 16]
    Tg = np.linspace(0.095, 0.185, 2)
    a.plot(Tg, 2 * Tg / np.pi, ls="--", color=muted, lw=1.5, label="2T/π")
    a.axhline(np.mean([r["kin_x"] / 4 for r in s16]), color=ink, lw=1, ls=":",
              label=r"Schranke $\langle -k_x\rangle/4$ = 0,143")
    a.axhspan(0.12, 0.143, color="0.9", lw=0, zorder=0)
    a.text(0.183, 0.1315, r"$\rho_s(0)$-Bereich", ha="right", va="center", fontsize=8.5, color=muted)
    a.set_xlim(0.095, 0.185); a.set_ylim(0, 0.155)
    a.set_xlabel("T / t"); a.set_ylabel(r"$\rho_s$")
    a.set_title(f"U = −4, n = 0,5: Steifigkeit, Schätzer {lab}", fontsize=10.5)
    a.legend(fontsize=8, frameon=False, loc="lower left")
    a.grid(color="0.92", lw=0.6); a.spines[["top", "right"]].set_visible(False)
fig.tight_layout(); fig.savefig("data/stage2b/stage2c.png", dpi=130)
print("figure: data/stage2b/stage2c.png")
