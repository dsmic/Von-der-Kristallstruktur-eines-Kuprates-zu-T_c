"""Figure for notes/tutorial_feldfaktor.md: stiffness against the factor g (4x4, 7+7, U 8, tau 0.5). Numbers: ref/feldfaktor.json ([K, b, H] / 4N and jackknife values); --collect rebuilds it from the raw data
data/nqs/resp44/*.npz (field_response.py, not in the repository). Usage: python fig_feldfaktor.py [--collect]"""
import os, sys, json
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
R = os.path.dirname(os.path.abspath(__file__)); TXT, TXT2, GRID, BLUE, ORANGE = "#1f1f1f", "#6b6b6b", "#e6e6e6", "#257de0", "#d9601a"
plt.rcParams.update({"font.size": 10.5, "axes.edgecolor": TXT2, "axes.labelcolor": TXT, "xtick.color": TXT2, "ytick.color": TXT2, "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 170})
def collect(s):
    D = np.load(os.path.join(R, "..", "data", "nqs", "resp44", s + "_t0.5.npz")); m = len(D["s"]) // 16 * 16; bl = lambda t: t[:m].reshape(16, -1, *t.shape[1:]).sum(1); g = D["gP"]
    B = [bl(t) for t in (D["s"], D["E"], D["K"], D["b"] @ g, np.einsum("i,bij,j->b", g, D["H"], g), np.einsum("i,bij,j->b", g, D["Q"], g))]
    def f(w): s_, E, K, b, H, Q = (w @ t for t in B); return np.array([K / s_, b / s_, H / s_ - (E / s_ - float(D["Er"])) * Q / s_]) / (4 * 16)
    o = np.ones(16); return f(o), np.array([f(o - np.eye(16)[i]) for i in range(16)])
REF = os.path.join(R, "ref", "feldfaktor.json")
if "--collect" in sys.argv: json.dump({s: dict(zip(("v", "jack"), (x.round(9).tolist() for x in collect(s)))) for s in ("xu", "hg")}, open(REF, "w"), indent=0)
def load(s): d = json.load(open(REF))[s]; return np.array(d["v"]), np.array(d["jack"])
fig, ax = plt.subplots(1, 2, figsize=(10.6, 4.4), gridspec_kw={"wspace": .24}); x = np.linspace(0, 2, 101)
for a, s, t, ex, yl in ((ax[0], "xu", "Xu-Hüpfterme", .0588, (.05, .15)), (ax[1], "hg", "Hg-Hüpfterme", .1999, (.193, .246))):
    v, J = load(s); c = lambda v: v[0] + 2 * v[1] * x + v[2] * x * x; y = c(v); e = np.sqrt(15 * np.var([c(j) for j in J], axis=0)); gs = -v[1] / v[2]
    a.fill_between(x, y - e, y + e, color=BLUE, alpha=.18, lw=0); a.plot(x, y, color=BLUE, lw=2, label="Krümmung der Energie"); a.plot(x, v[0] + v[1] * x, color=ORANGE, lw=2, ls=(0, (5, 3)), label="aus dem Strom"); a.axhline(ex, color=TXT, lw=2, label="exakt")
    a.plot(1, v[0] + v[1], "s", color=ORANGE, ms=9); a.plot(1, v.sum() + v[1], "o", color=BLUE, ms=8, mfc="white", mew=2); a.plot(gs, v[0] - v[1] ** 2 / v[2], "o", color=BLUE, ms=10)
    dy = (yl[1] - yl[0]) / 100; a.annotate(f"bisher: {v[0] + v[1]:.3f}", (1, v[0] + v[1]), (1.06, v[0] + v[1] + 5 * dy), color=TXT); a.annotate(f"bester Faktor {gs:.2f}: {v[0] - v[1] ** 2 / v[2]:.3f}", (gs, v[0] - v[1] ** 2 / v[2]), (gs - .75, v[0] - v[1] ** 2 / v[2] - 8 * dy if s == "xu" else v[0] - v[1] ** 2 / v[2] - 8 * dy), color=TXT)
    a.annotate(f"starr: {v[0]:.3f}", (0, v[0]), (.06, v[0] - 1 * dy), color=TXT); a.set_ylim(*yl); a.set_xlim(0, 2); a.set_title(t, loc="left", fontsize=11.5, color=TXT); a.set_xlabel("Faktor $g$ auf dem Feld, das der Zustand sieht"); a.grid(color=GRID, lw=.7); a.set_axisbelow(True); print(s, v, gs, v[0] - v[1] ** 2 / v[2])
ax[0].set_ylabel(r"Steifigkeit $\rho/t$"); h, l = ax[0].get_legend_handles_labels(); fig.legend(h, l, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(.5, 1.03)); fig.savefig(os.path.join(R, "..", "notes", "fig", "feldfaktor.png"), bbox_inches="tight")
