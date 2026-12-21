# 14.12.2026: training curves 12x12 (Hg, 64+64, AP/AP): SBP g1212_A0 (+A0b) vs Slater s1212
import re, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
import os; _HERE = os.path.dirname(os.path.abspath(__file__))
R = os.path.join(_HERE, "..", "..", "..", "data", "nqs") + "/"
def read(f, off=0):
    d = [(int(m.group(1)) + off, float(m.group(2)) / 144) for m in re.finditer(r"^it (\d+): E=([-\d.]+)", open(R + f).read(), re.M)]
    return zip(*d)
runs = [("SBP g1212_A0, ns 4096, Start: 16×8-Zustand übertragen", "q1212/v5090/g1212_A0.out", 0, "#2a6fdb", "-"),
        ("SBP Fortsetzung g1212_A0b, lr 0.005", "q1212/v5090/g1212_A0b.out", 500, "#2a6fdb", "--"),
        ("Slater s1212, ns 2048, Start von Null", "slater/v/s1212.out", 0, "#e0742b", "-")]
final = [("SBP A0", 500, -109.013, 0.014, "#2a6fdb"), ("SBP A0b", 700, -109.169, 0.013, "#2a6fdb"), ("Slater", 500, -107.465, 0.021, "#e0742b")]
fig, axs = plt.subplots(1, 2, figsize=(11, 4.2))
for ax, (x0, ylim) in zip(axs, [(0, (-0.765, -0.70)), (200, (-0.762, -0.738))]):
    for lab, f, off, c, ls in runs:
        x, y = read(f, off); ax.plot(x, y, ls, color=c, lw=2, label=lab, marker="o", ms=3)
    for lab, it, e, de, c in final:
        ax.errorbar([it + 8], [e / 144], yerr=[de / 144], fmt="D", color=c, ms=6, mfc="white", mew=1.5)
    ax.set_xlim(x0, 720); ax.set_ylim(*ylim); ax.grid(alpha=0.25)
    ax.set_xlabel("Iteration"); ax.set_ylabel("E / Platz (t)")
axs[0].set_title("12×12 Hg, n = 0.889: Trainingsverlauf"); axs[1].set_title("Ausschnitt ab Iteration 200")
axs[0].legend(fontsize=8, loc="upper right")
axs[1].annotate("Rauten: Endauswertung\n(65536 bzw. 32768 Samples)", (0.03, 0.05), xycoords="axes fraction", fontsize=8)
axs[1].annotate("Abstand ≈ 0.011 t/Platz", (520, (-109.1 - 107.47) / 2 / 144), fontsize=9)
fig.tight_layout(); fig.savefig(os.path.join(_HERE, "train1212.png"), dpi=150)
