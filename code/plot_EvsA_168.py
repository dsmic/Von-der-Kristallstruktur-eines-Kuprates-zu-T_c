"""E vs A for Hg 16x8 (54+54, U=8): forward A-scan fh168_* (from rh168_A0c, 200 it decay) and reverse pair rh168_*.
Points with error bars; short tangent segments with slope <dH/dA> (current) where measured; parabolas E0 + 2 N rho A^2.
Reads json (E, dE) and, for the current, the 'current <dH/dA_[xy]> = J ... +- dJ' line of the .out file.
Usage: python plot_EvsA_168.py [dir ...]  (default: data/nqs/rh168/ascan/final, .../ascan/live, data/nqs/rh168/final, data/nqs/rh168)"""
import glob, json, os, re, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

R = os.path.dirname(os.path.dirname(os.path.abspath(__file__))) + "/"
dirs = sys.argv[1:] or [R + "data/nqs/rh168/ascan/final", R + "data/nqs/rh168/ascan/live", R + "data/nqs/rh168/final", R + "data/nqs/rh168"]
N = 128


def load(prefix):
    """{A: (E, dE, J, dJ)} for tags prefix*; first directory that has a tag wins; current from cj168_* files for rh168."""
    out = {}
    for d in dirs:
        for f in sorted(glob.glob(os.path.join(d, prefix + "*.json"))):
            tag = os.path.basename(f)[:-5]
            if tag.startswith("rh168_x0.075") and not tag.endswith("c"):
                continue   # cold-phase state, not part of the pair
            if ("_y" in tag) != prefix.endswith("_y"):
                continue   # x and y twists are separate series
            r = json.load(open(f)); A = float(r["A"])
            if A in out:
                continue
            J = dJ = None
            for g in (f[:-5] + ".out", os.path.join(os.path.dirname(f), "..", "cj168" + tag[5:] + ".out"),
                      os.path.join(d, "cj168" + tag[5:] + ".out")):
                if os.path.exists(g):
                    m = re.search(r"current <dH/dA_[xy]> = ([-\d.]+) [+-][\d.]+j \+- ([\d.]+)", open(g).read())
                    if m:
                        J, dJ = float(m.group(1)), float(m.group(2)); break
            out[A] = (r["E"], r["dE"], J, dJ)
    return out


fwd, rev, fy = load("fh168_"), load("rh168_"), load("fh168_y")
fig, ax = plt.subplots(figsize=(7, 4.8))
Ag = np.linspace(0, 0.085, 200)
cols = {"fwd": "#2a6fdb", "rev": "#e07a1f"}
for lab, S, c, mk in (("vorwärts (fh168, von rh168_A0c)", fwd, cols["fwd"], "o"), ("rückwärts (rh168)", rev, cols["rev"], "s")):
    if not S:
        continue
    A = np.array(sorted(S)); E = np.array([S[a][0] for a in A]); dE = np.array([S[a][1] for a in A])
    ax.errorbar(A, E, dE, fmt=mk, color=c, ms=7, capsize=3, lw=1.5, label=lab, zorder=3)
    for a in A:   # tangent with slope J
        J = S[a][2]
        if J is not None:
            h = 0.008; ax.plot([a - h, a + h], [S[a][0] - J * h, S[a][0] + J * h], color=c, lw=2, alpha=0.8, zorder=2)
    if 0.0 in S:
        E0 = S[0.0][0]
        rhoJ = [S[a][2] / (4 * N * a) for a in A if a > 0 and S[a][2] is not None]
        if rhoJ:
            rj = np.mean(rhoJ)
            ax.plot(Ag, E0 + 2 * N * rj * Ag ** 2, "--", color=c, lw=1, label=f"Parabel mit ρ aus Strom ({rj:.3f})")
        if len(A) >= 2:   # least-squares rho from Delta E (E0 fixed)
            m = A > 0; w = 1 / dE[m] ** 2; x = 2 * N * A[m] ** 2
            rd = np.sum(w * x * (E[m] - E0)) / np.sum(w * x * x)
            ax.plot(Ag, E0 + 2 * N * rd * Ag ** 2, ":", color=c, lw=1.2, label=f"Parabel mit ρ aus ΔE ({rd:.3f})")
if fy and 0.0 in fwd:   # y twist, same A=0 state as the forward x line
    c = "#2a9d5c"; E0 = fwd[0.0][0]
    for a, (E, dE, J, dJ) in fy.items():
        ax.errorbar([a], [E], [dE], fmt="D", color=c, ms=7, capsize=3, lw=1.5, label="y-Verdrehung (fh168_y)", zorder=3)
        h = 0.008; ax.plot([a - h, a + h], [E - J * h, E + J * h], color=c, lw=2, alpha=0.8, zorder=2)
        ry = J / (4 * N * a)
        ax.plot(Ag, E0 + 2 * N * ry * Ag ** 2, "--", color=c, lw=1, label=f"y-Parabel mit ρ_y aus Strom ({ry:.3f})")
ax.set_xlabel("A (Peierls-Phase pro Bindung, x bzw. y)")
ax.set_ylabel("E")
ax.set_title("Hg 16×8, U=8, 54+54 — Striche: Steigung aus dem Strom", fontsize=11)
ax.grid(alpha=0.25)
ax.legend(fontsize=8, loc="upper left")
fig.tight_layout()
out = R + "plots/EvsA_168.png"
fig.savefig(out, dpi=130)
print(out)
for lab, S in (("fwd", fwd), ("rev", rev), ("y", fy)):
    for a in sorted(S):
        E, dE, J, dJ = S[a]
        print(lab, a, f"E={E:.4f}({dE:.4f})", "" if J is None else f"J={J:.3f}({dJ:.3f})" + (f" rho_J={J / (4 * N * a):.4f}" if a else ""))
