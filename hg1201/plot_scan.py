"""Overlay DFT bands with one-band Wannier bands of several window choices -> bands_scan.png"""
import re, sys, json
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, numpy as np
ef = float(re.search(r"the Fermi energy is\s+([-\d.]+)", open("scf.out").read()).group(1))
d = np.loadtxt("bands.dat.gnu"); k = d[:, 0]; e = d[:, 1] - ef
br = np.where(np.diff(k) < 0)[0] + 1
fig, ax = plt.subplots(figsize=(7, 5))
for sk, se in zip(np.split(k, br), np.split(e, br)):
    ax.plot(sk, se, color="0.65", lw=1.0)
pars = {json.loads(l)["label"].split()[0]: json.loads(l) for l in open("hr_params.jsonl")}
cols = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]
for c, lab in zip(cols, sys.argv[1:]):
    w = np.loadtxt(f"scan_{lab}/hg1201_band.dat")
    p = pars[lab]
    ax.plot(w[:, 0] / w[:, 0].max() * k.max(), w[:, 1] - ef, color=c, lw=1.8,
            label=f"{p['label'].split(' spread')[0]}: t={p['t']:.3f}, t'/t={p['tp/t']:.2f}, t''/t={p['tpp/t']:.2f}")
nk = len(np.split(k, br)[0]); ticks = [k[min(i, nk - 1)] for i in (0, 40, 80, 136, 166)]
ax.set_xticks(ticks); ax.set_xticklabels(["Γ", "X", "M", "Γ", "Z"])
for t in ticks: ax.axvline(t, color="0.9", lw=0.8)
ax.axhspan(-0.45, 0.10, color="0.93", lw=0, zorder=0)
ax.axhline(0, color="0.5", lw=0.8, ls="--"); ax.set_ylim(-3, 3); ax.set_xlim(0, k.max())
ax.set_ylabel(r"$E-E_F$ (eV)"); ax.legend(fontsize=7.5, frameon=False, loc="upper left")
ax.set_title("Hg1201, PBE: one-band Wannier for different energy windows (grey band: frozen window)", fontsize=9)
fig.tight_layout(); fig.savefig("bands_scan.png", dpi=130); print("bands_scan.png")
