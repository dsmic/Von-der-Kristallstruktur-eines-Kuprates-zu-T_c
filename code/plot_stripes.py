"""Hole density per column 1 - n(x) from dmrg_cyl.jl output (tag.txt), one panel per run, two largest chi.
Usage: python code/plot_stripes.py out.png tag1.txt:label1 [tag2.txt:label2 ...]
"""
import re
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

out, runs = sys.argv[1], [a.split(":", 1) for a in sys.argv[2:]]


def parse(fn):
    d, cur = {}, None
    for line in open(fn):
        if line.startswith("# chi"):
            cur = int(re.match(r"# chi (\d+)", line).group(1))
        elif line.startswith("density") and cur is not None:
            d[cur] = np.array([float(v) for v in re.findall(r"[-\d.]+", line.split(":", 1)[1])])
    return d


ink, muted, grid = "#1f2328", "#57606a", "#d8dee4"
cols = {0: "#9ec5f0", 1: "#1f5fa8"}   # one hue, light -> dark = smaller -> larger chi
fig, axes = plt.subplots(len(runs), 1, figsize=(9, 2.6 * len(runs)), sharex=True, squeeze=False)
for ax, (fn, lab) in zip(axes[:, 0], runs):
    d = parse(fn); chis = sorted(d)[-2:]
    for k, c in enumerate(chis):
        h = 1 - d[c]; x = np.arange(len(h))
        ax.plot(x, h, "-o", color=cols[k if len(chis) == 2 else 1], lw=2, ms=4, label=f"χ = {c}", zorder=2 + k)
    h = 1 - d[chis[-1]]; p = h.mean()
    ax.axhline(p, color=muted, lw=1, ls="--", zorder=1)
    pk = [i for i in range(1, len(h) - 1) if h[i] > h[i - 1] and h[i] >= h[i + 1]]   # stripe centres = hole maxima
    for i in pk:
        ax.axvline(i, color=grid, lw=6, zorder=0)
    inner = h[3:-3]; amp = (inner.max() - inner.min()) / 2
    ax.set_title(f"{lab}:  {len(pk)} Maxima, mittlerer Abstand {np.mean(np.diff(pk)):.2f},  Amplitude ±{amp:.3f}  (gestrichelt: p = {p:.3f})"
                 if len(pk) > 1 else lab,
                 loc="left", fontsize=10, color=ink)
    ax.set_ylabel("Lochdichte 1 − n(x)", color=muted, fontsize=9)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.tick_params(colors=muted, labelsize=8); ax.grid(axis="y", color=grid, lw=0.6); ax.set_axisbelow(True)
    ax.legend(frameon=False, fontsize=8, loc="lower right", bbox_to_anchor=(1.0, 1.08), ncol=2)
axes[-1, 0].set_xlabel("Spalte x (offener Rand bei 0 und 31; je Spalte Mittel über 4 Plätze um den Zylinder)", color=muted, fontsize=9)
fig.tight_layout(); fig.savefig(out, dpi=150)
print("saved", out)
