"""Training history 12x6 t'=0 (q126_s1 cold start 500 it, then 200-it continuations from q126_s1). hist = E every 5 it."""
import json
import matplotlib.pyplot as plt
import numpy as np

D = "data/nqs/hist/"
ld = lambda t: json.load(open(D + t + ".json"))
fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.5), gridspec_kw=dict(width_ratios=[1, 1.4]))
s = ld("q126_s1"); h = np.array(s["hist"]); it = 5 * np.arange(1, len(h) + 1)
a1.plot(it, h, ".-", color="0.3", lw=1, ms=3)
a1.set_ylim(-56.2, -50); a1.set_xlabel("Iteration"); a1.set_ylabel("E"); a1.set_title("q126_s1: Kaltstart A=0 (500 it)")
a1.axhline(s["E"], color="k", ls=":", lw=1); a1.grid(alpha=.3)
runs = [("tq126_A0c", "A=0", "C0", "-"), ("tq126_A0c_cy", "A=0 cy", "C0", "--"),
        ("tq126_x0.10", "x 0.10", "C3", "-"), ("tq126_x0.10_cy", "x 0.10 cy", "C3", "--"),
        ("tq126_y0.10", "y 0.10", "C2", "-"), ("tq126_x0.15", "x 0.15", "C1", "-")]
w = 5
for tag, lab, c, ls in runs:
    d = ld(tag); h = np.array(d["hist"]); it = 500 + 5 * np.arange(1, len(h) + 1)
    a2.plot(it, h, ls, color=c, lw=.6, alpha=.35)
    rm = np.convolve(h, np.ones(w) / w, "valid")
    a2.plot(it[w - 1:], rm, ls, color=c, lw=1.8, label=f"{lab}: E_eval = {d['E']:.4f}({d['dE']*1e4:.0f})")
    a2.errorbar(712 + 4 * runs.index((tag, lab, c, ls)), d["E"], d["dE"], fmt="o", color=c, ms=4, capsize=2)
a2.set_xlabel("Iteration (ab q126_s1)"); a2.set_ylabel("E"); a2.grid(alpha=.3)
a2.set_title("Fortsetzungen je 200 it (dünn: Einzelwerte, dick: gleitendes Mittel 25 it; Punkte: Endauswertung)", fontsize=9)
a2.legend(fontsize=8, loc="upper left", ncol=2); a2.set_ylim(-56.15, -55.35)
fig.suptitle("12×6 PBC, 31+31, U=8, t′=0 – Trainingsverlauf")
fig.tight_layout(); fig.savefig("plots/train_q126.png", dpi=130)
