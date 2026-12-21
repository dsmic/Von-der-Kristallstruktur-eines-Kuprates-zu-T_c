"""Hg 12x6 cy, twist x 0.10: constant-lr continuation (th126_x0.10_cy) vs. following decayed-lr continuation (th126_x0.10_cy2).
hist = single-iteration E every 5 it (4096 samples each). Dots with bars: final evaluation (262144 samples)."""
import json
import matplotlib.pyplot as plt
import numpy as np

D = "data/nqs/hist/"
ld = lambda t: json.load(open(D + t + ".json"))
fig, ax = plt.subplots(figsize=(10, 4.8))
ax.axvspan(300, 400, color="0.92", zorder=0)
ax.text(350, -57.975, "lr 0.02 → 0.002 (geometrisch)", ha="center", fontsize=8, color="0.35")
ax.text(250, -57.975, "lr 0.02", ha="center", fontsize=8, color="0.35")
w = 5
for tag, off, c, lab in [("th126_x0.10_cy", 0, "C3", "x 0.10, feste lr"), ("th126_x0.10_cy2", 200, "C1", "x 0.10, Fortsetzung mit Abklingphase"),
                         ("th126_A0c_cy", 0, "C0", "A=0, feste lr"), ("th126_A0c_cy2", 200, "C9", "A=0, Fortsetzung mit Abklingphase")]:
    if not __import__("os").path.exists(D + tag + ".json"):
        continue
    d = ld(tag); h = np.array(d["hist"]); it = off + 5 * np.arange(1, len(h) + 1)
    ax.plot(it, h, "-", color=c, lw=.6, alpha=.35)
    rm = np.convolve(h, np.ones(w) / w, "valid")
    ax.plot(it[w - 1:], rm, "-", color=c, lw=1.8, label=f"{lab}: E_eval = {d['E']:.4f}({d['dE']*1e4:.0f})")
    ax.errorbar(off + 206, d["E"], d["dE"], fmt="o", color=c, ms=5, capsize=3, mec="white", zorder=5)
ax.set_xlabel("Iteration (ab Start der Fortsetzungen)"); ax.set_ylabel("E"); ax.grid(alpha=.3)
ax.set_xlim(0, 412); ax.set_ylim(-58.62, -57.95); ax.legend(fontsize=8, loc="lower left")
ax.set_title("Hg 12×6 cy, 31+31, U=8, t′=−0.19, t″=0.18 — dünn: Einzelwerte alle 5 it, dick: gleitendes Mittel über 25 it, "
             "Punkte: Endauswertung", fontsize=8.5)
fig.tight_layout(); fig.savefig("plots/train_hg_decay.png", dpi=130)
