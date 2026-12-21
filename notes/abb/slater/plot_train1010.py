# 14.12.2026: training curves 10x10 (Hg, 44+44, APBC-x), comparable protocols (ns 2048, lr 0.02, decay = last 100 it)
import re, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
import os; _HERE = os.path.dirname(os.path.abspath(__file__))
R = os.path.join(_HERE, "..", "..", "..", "data", "nqs") + "/"
def read(f, off=0):
    d = [(int(m.group(1)) + off, float(m.group(2)) / 100) for m in re.finditer(r"^it (\d+): E=([-\d.]+)", open(R + f).read(), re.M)]
    return zip(*d)
B, O = "#2a6fdb", "#e0742b"
runs = [("SBP g1010_A0, 400 it", "q1212b/v5090b/g1010_A0.out", 0, B, "-", "o"),
        ("SBP b1010, 300 it (wie s1010)", "slater/v/b1010.out", 0, "#7fa8ec", "-", "s"),
        ("Slater s1010, 300 it", "slater/v/s1010.out", 0, O, "-", "o"),
        ("Slater s1010c, +200 it, lr 0.005", "slater/v/s1010c.out", 300, O, "--", "o")]
final = [(400, -77.148, .013, B), (300, -76.196, .020, "#7fa8ec"), (300, -76.723, .017, O), (500, -76.829, .016, O)]
fig, axs = plt.subplots(1, 2, figsize=(11, 4.2))
for ax, (x0, ylim) in zip(axs, [(0, (-0.78, -0.70)), (150, (-0.777, -0.735))]):
    for lab, f, off, c, ls, mk in runs:
        x, y = read(f, off); ax.plot(x, y, ls, color=c, lw=2, label=lab, marker=mk, ms=3)
    for it, e, de, c in final:
        ax.errorbar([it + 6], [e / 100], yerr=[de / 100], fmt="D", color=c, ms=6, mfc="white", mew=1.5)
    ax.axhline(-77.437 / 100, color="0.45", lw=1, ls=":", label="SBP joint j105_1010 (Endwert)")
    ax.set_xlim(x0, 520); ax.set_ylim(*ylim); ax.grid(alpha=0.25)
    ax.set_xlabel("Iteration"); ax.set_ylabel("E / Platz (t)")
axs[0].set_title("10×10 Hg, n = 0.88: Trainingsverlauf"); axs[1].set_title("Ausschnitt ab Iteration 150")
axs[0].legend(fontsize=8, loc="upper right")
axs[1].annotate("Rauten: Endauswertung (65536 bzw. 32768 Samples)\nAbklingphase: jeweils letzte 100 it", (0.40, 0.86), xycoords="axes fraction", fontsize=8)
fig.tight_layout(); fig.savefig(os.path.join(_HERE, "train1010.png"), dpi=150)
