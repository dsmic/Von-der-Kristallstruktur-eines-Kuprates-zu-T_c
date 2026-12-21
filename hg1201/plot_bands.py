"""Plot QE band structure (bands.dat.gnu from bands.x) around E_F; Fermi level read from scf.out.
Usage: python plot_bands.py [wannier_band.dat]  -> bands.png
Optional second argument: Wannier-interpolated band (seedname_band.dat) to overlay."""
import re
import sys

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ef = float(re.search(r"the Fermi energy is\s+([-\d.]+)", open("scf.out").read()).group(1))
d = np.loadtxt("bands.dat.gnu")
k = d[:, 0]; e = d[:, 1] - ef
breaks = np.where(np.diff(k) < 0)[0] + 1
fig, ax = plt.subplots(figsize=(6.5, 5))
for seg_k, seg_e in zip(np.split(k, breaks), np.split(e, breaks)):
    ax.plot(seg_k, seg_e, color="#2a78d6", lw=1.2)
kmax = k.max()
if len(sys.argv) > 1:
    w = np.loadtxt(sys.argv[1])
    ax.plot(w[:, 0] / w[:, 0].max() * kmax, w[:, 1] - ef, color="#eb6834", lw=1.6, ls="--", label="Wannier (1 Band)")
    ax.legend(frameon=False, fontsize=9)
# high-symmetry ticks: path G-X-M-G-Z with 40/40/56/30 points, positions from the k coordinate
seg = [0, 40, 80, 136, 166]
nk = len(np.split(k, breaks)[0])
ticks = [k[min(i, nk - 1)] for i in seg]
ax.set_xticks(ticks); ax.set_xticklabels(["Γ", "X", "M", "Γ", "Z"])
for t in ticks:
    ax.axvline(t, color="0.85", lw=0.8)
ax.axhline(0, color="0.5", lw=0.8, ls="--")
ax.set_ylim(-8, 4); ax.set_xlim(0, kmax)
ax.set_ylabel(r"$E - E_F$ (eV)")
ax.set_title("HgBa$_2$CuO$_4$, PBE (QE 7.6, PseudoDojo NC)", fontsize=10)
fig.tight_layout(); fig.savefig("bands.png", dpi=130)
print("bands.png, E_F =", ef)
