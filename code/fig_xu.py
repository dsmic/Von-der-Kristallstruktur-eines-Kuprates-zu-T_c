"""Figures for notes/ergebnisse_xu_punkt.md (Xu point, VAFQMC): (1) stripe map, holes and staggered spin per column, 12x12 and 16x8 (canonical stripe states
xs12t, ys8); (2) vertex part of the d-wave pair correlation against distance, 12x12; (3) transverse response at the 10 twists, 12x12; (4) energy against local stiffness of the four 12x12 states with the measured stiffness.
The plotted numbers are in code/ref/xu_fig.json (public); `--collect` rebuilds that file from data/nqs (not public).
Usage: python code/fig_xu.py [--collect] -> notes/fig/xu_{streifen,paarplateau,twists,energie_rho}.png"""
import os, sys, json, glob
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."); REF = os.path.join(ROOT, "code", "ref", "xu_fig.json"); OUT = os.path.join(ROOT, "notes", "fig")
BLUE, ORANGE, AQUA, TXT, TXT2, GRID = "#257de0", "#f47230", "#00b894", "#1f1f1f", "#6b6b6b", "#e6e6e6"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": TXT2, "axes.labelcolor": TXT, "xtick.color": TXT2, "ytick.color": TXT2,
                     "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 160, "figure.facecolor": "white"})
save = lambda f, n: (f.savefig(os.path.join(OUT, n), bbox_inches="tight"), plt.close(f))

def collect():
    J = lambda f: json.load(open(os.path.join(ROOT, "data", "nqs", f))); G = lambda s: sorted(glob.glob(os.path.join(ROOT, "data", "nqs", s)))
    r4 = lambda a, k=5: np.round(np.asarray(a), k).tolist(); D = {"stripes": {}, "pair": {}, "trans": {}}
    for name, f in (("12x12", "v3060t/run/xs12t_ev.json"), ("16x8", "v3090x/run/ys8_ev.json")):
        d = J(f); D["stripes"][name] = dict(Lx=d["Lx"], Ly=d["Ly"], n=r4(d["n_i"], 4), dn=r4(d["dn_i"], 4), sz=r4(d["sz_i"], 4), dsz=r4(d["dsz_i"], 4), source=f)
    for name, fs in (("hom_bcs", G("v3060t/run/xb_0*.json")), ("hom_n", G("v3060t/run/xn_0*.json")), ("str_bcs", G("v3090x/run/xsb_ev.json")), ("str_n", G("v3090x/run/xsn_ev.json"))):
        R = {}                                            # distance along an axis -> values (x and y direction, all twists)
        for f in fs:
            for k, v in json.load(open(f))["pair_vert"].items():
                x, y = map(int, k.split(","))
                if not (x and y): R.setdefault(x + y, []).append(v)
        r = sorted(R); V = {k: np.array(R[k]) for k in r}  # many twists: scatter of the values; one twist: statistical errors
        e = [V[k][:, 0].std(ddof=1) / np.sqrt(len(V[k])) if len(fs) > 1 else np.sqrt((V[k][:, 1]**2).sum()) / len(V[k]) for k in r]
        D["pair"][name] = dict(r=r, P=r4([V[k][:, 0].mean() for k in r], 6), dP=r4(e, 6), twists=len(fs))
    for name, p in (("bcs", "xbT_"), ("n", "xnT_")):
        T = []
        for f in G(f"vtrans/run/{p}*.json"):
            d = json.load(open(f)); T.append(r4([d["tsx"], d["tsy"], (d["rho_T_x_m1"] + d["rho_T_y_m1"]) / 2, np.hypot(d["drho_T_x_m1"], d["drho_T_y_m1"]) / 2]))
        D["trans"][name] = T
    # energy per site and local stiffness (mean of x and y) of the 12x12 states: all evaluations of a twist pooled, then mean over the twists; "one": a single twist
    TW = [f"{a[0]}_{a[1]}" for a in (l.split() for l in open(os.path.join(ROOT, "code", "ref", "xu_twists.txt")))]
    def en(ps):
        d = [J(p) for p in ps]; e, w = np.array([x.get("E_H", x["E"]) for x in d]) / 144, np.array([144 / x["dE"] for x in d])**2; return (e * w).sum() / w.sum(), w.sum()**-.5
    def rho(ps): d = [J(p) for p in ps]; v = np.array([(x["rho_a_x"] + x["rho_a_y"]) / 2 for x in d]); return v.mean(), np.sqrt(sum(x["drho_a_x"]**2 + x["drho_a_y"]**2 for x in d)) / 2 / len(d)
    def st(E, R):                                         # E, R: per twist the list of files; error of the mean from the statistical errors or the scatter, the larger one
        e = np.array([en(p) for p in E]); s = np.sqrt((e[:, 1]**2).sum()) / len(e); s = max(s, e[:, 0].std(ddof=1) / np.sqrt(len(e))) if len(e) > 1 else s
        return dict(E=round(e[:, 0].mean(), 5), dE=round(s, 5), twists=len(e), **(dict(zip(("rho", "drho"), np.round(rho(R), 5).tolist())) if R else {}))
    V, Z = "v3060t/run/", "v3060d/run/"; T4 = ("0.222_0.062", "0.25_0.167", "0.333_0.125", "0.375_0.056")
    D["energy"] = dict(hom_n=st([[f"{Z}xcA_{t}.json"] for t in TW], [f"{Z}xcAr_{t}.json" for t in T4]), hom_n_low=st([[f"{Z}xcB_{t}.json"] for t in TW], None),
                       hom_bcs=st([[f"{V}xb_{t}.json", f"{V}xbr_{t}.json", f"vtrans/run/xbT_{t}.json"] for t in TW], [f"{V}xbr_{t}.json" for t in TW]),
                       str_n=st([["v3090x/run/xsn_ev.json", "box_ysb/xsnT.json"]], ["v3090x/run/xsr.json"]), str_bcs=st([["v3090x/run/xsb_ev.json", "v3090x/run/xsbr.json", "box_ysb/xsbT.json"]], ["v3090x/run/xsbr.json"]))
    json.dump(D, open(REF, "w"))
if "--collect" in sys.argv: collect()
D = json.load(open(REF))

# ---- (1) stripes
fig = plt.figure(figsize=(12.6, 8.2)); gs = fig.add_gridspec(3, 2, height_ratios=[4.6, 1.15, 1.15], width_ratios=[12, 16], hspace=.1, wspace=.12)
for c, (name, lab) in enumerate((("12x12", "12×12: zwei Streifen"), ("16x8", "16×8: vier Streifen"))):
    d = D["stripes"][name]; Lx, Ly = d["Lx"], d["Ly"]; n, s = (np.array(d[k]).reshape(Ly, Lx) for k in ("n", "sz")); h = 1 - n
    a = fig.add_subplot(gs[0, c]); a.set_title(lab, fontsize=11, color=TXT, loc="left")
    for y in range(Ly):
        for x in range(Lx):
            g = .93 - .33 * np.clip((h[y, x] - .085) / .08, 0, 1); a.add_patch(plt.Circle((x, y), 2 * np.sqrt(h[y, x] / np.pi), color=(g, g, g), lw=0, zorder=1)); l = 1.45 * s[y, x]
            a.annotate("", xy=(x, y + l), xytext=(x, y - l), arrowprops=dict(arrowstyle="-|>", color=BLUE if l > 0 else ORANGE, lw=1.3, mutation_scale=7, shrinkA=0, shrinkB=0), zorder=2)
    a.set_aspect("equal", anchor="S"); a.set_xlim(-.6, Lx - .4); a.set_ylim(-.6, Ly - .4); a.set_xticks([]); a.set_yticks([]); [a.spines[k].set_visible(False) for k in ("left", "bottom")]
    st = (-1.)**(np.add.outer(np.arange(Ly), np.arange(Lx))); hc, sc = h.mean(0), (s * st).mean(0); sc = sc * np.sign(sc[np.argmax(np.abs(sc))]); x = np.arange(Lx)
    b = fig.add_subplot(gs[1, c]); b.axhline(.125, color=TXT2, ls="--", lw=1); b.plot(x, hc, "o-", color=TXT, lw=1.8, ms=5); b.set_ylim(.07, .185); b.set_xticklabels([]); c == 0 and b.text(3, .128, "Mittel 1/8", fontsize=9, color=TXT2, ha="center", va="bottom")
    e = fig.add_subplot(gs[2, c]); e.axhline(0, color=TXT2, lw=1); e.plot(x, sc, "s-", color=AQUA, lw=1.8, ms=5); e.set_ylim(-.34, .34); e.set_xlabel("Spalte $x$")
    for q in (b, e): q.set_xlim(-.6, Lx - .4); q.set_xticks(range(0, Lx, 2)); q.grid(axis="y", color=GRID, lw=.7); q.set_axisbelow(True)
    if c == 0: b.set_ylabel("Löcher\npro Platz"); e.set_ylabel("Spinordnung")
    k = {"12x12": 2, "16x8": 4}[name]; print(name, "holes/site per column", hc.round(3), "holes per stripe and unit length", round(h.sum() / Ly / k, 3), "spin", sc.round(3))
save(fig, "xu_streifen.png")

# ---- (2) pair plateau
fig, a = plt.subplots(figsize=(7.4, 4.1)); a.axhspan(4 * .014**2 * 1e3, 4 * .020**2 * 1e3, color="#ececec", lw=0, zorder=0); a.text(4.5, .97, "grau: Xu et al.", fontsize=9.5, color=TXT2, va="center", ha="center")
for k, col, mk, mfc, ls, lab, dy in (("hom_bcs", BLUE, "o", BLUE, "-", "homogen, gepaart", 0), ("str_bcs", AQUA, "s", AQUA, "-", "Streifen, gepaart", 0), ("str_n", AQUA, "s", "white", "--", "Streifen, ungepaart", 0), ("hom_n", ORANGE, "D", ORANGE, "-", "homogen, ungepaart", 0)):
    d = D["pair"][k]; r, P, e = (np.array(d[q]) for q in ("r", "P", "dP")); m = r >= 2
    a.errorbar(r[m], P[m] * 1e3, e[m] * 1e3, fmt=mk + ls, color=col, mfc=mfc, mec=col, ms=6.5, lw=1.8, mew=1.5); a.text(6.14, P[-1] * 1e3 + dy, lab, color=TXT, fontsize=9.5, va="center"); print(k, d["twists"], dict(zip(d["r"], (P * 1e3).round(2))), (e * 1e3).round(2))
a.set_xlim(2.35, 7.75); a.set_ylim(-.45, 5); a.set_xticks([3, 4, 5, 6]); a.set_xlabel("Abstand der beiden Paare (Gitterplätze)", x=.42); a.set_ylabel("Paarkorrelation ($10^{-3}$)"); a.grid(axis="y", color=GRID, lw=.7); a.set_axisbelow(True)
save(fig, "xu_paarplateau.png")

# ---- (3) transverse response per twist
fig, a = plt.subplots(figsize=(8.6, 4.0)); B, N = (np.array(D["trans"][k]) for k in ("bcs", "n")); assert np.allclose(B[:, :2], N[:, :2]); o = np.arange(len(B))
for T, col, mk, lab, sh in ((B, BLUE, "o", "gepaart", -.09), (N, ORANGE, "D", "ungepaart", .09)):
    m = T[:, 2].mean(); a.axhline(m, color=col, lw=1.3, ls="--", zorder=1); a.errorbar(o + sh, T[:, 2] * 1, T[:, 3], fmt=mk, color=col, ms=7, lw=1.8, zorder=3)
    a.text(9.55, m, f"{lab}\nMittel {'+' if m > 0 else '−'}{abs(m):.4f}", color=TXT, fontsize=9.5, va="center"); print(lab, m, T[:, 2].std(ddof=1) / np.sqrt(len(T)), T[:, 2].min(), T[:, 2].max())
a.axhline(0, color=TXT, lw=1); a.set_xlim(-.5, 9.4); a.set_xticks(o); a.set_xticklabels([f"{x:.2f}\n{y:.2f}" for x, y in B[:, :2]], fontsize=9); a.set_xlabel("Twist: oben $x$-, unten $y$-Richtung (Einheit $2\\pi$)"); a.set_ylabel(r"transversale Antwort $\rho_T/t$"); a.grid(axis="y", color=GRID, lw=.7); a.set_axisbelow(True)
save(fig, "xu_twists.png")

# ---- (4) energy against local stiffness, with the measured superfluid stiffness of Hg1201 (0.036 t at 74 K, 0.046 t at 97 K)
fig, a = plt.subplots(figsize=(7.6, 4.3)); R = D["energy"]; a.axvspan(.036, .046, color="#ececec", lw=0, zorder=0); a.text(.041, -.7362, "gemessen\n(Hg1201)", fontsize=9.5, color=TXT2, ha="center", va="top")
for k, col, mk, mfc, lab, dy in (("hom_n", ORANGE, "D", ORANGE, "homogen, ungepaart", .00055), ("hom_bcs", BLUE, "o", BLUE, "homogen, gepaart", -.00085), ("str_n", AQUA, "s", "white", "Streifen, ungepaart", .0004), ("str_bcs", AQUA, "s", AQUA, "Streifen, gepaart", -.0007)):
    d = R[k]; a.errorbar(d["rho"], d["E"], d["dE"], d["drho"], fmt=mk, color=col, mfc=mfc, mec=col, ms=8, lw=1.6, mew=1.6, zorder=3); a.text(d["rho"], d["E"] + dy, lab, fontsize=9.5, color=TXT, ha="center", va="bottom"); print(k, d)
u, l = R["hom_n"], R["hom_n_low"]; a.plot([u["rho"]] * 2, [u["E"], l["E"]], ":", color=ORANGE, lw=1.5, zorder=2); a.errorbar(u["rho"], l["E"], l["dE"], fmt="D", color=ORANGE, mfc="white", mec=ORANGE, ms=7, lw=1.4, mew=1.4, zorder=3); print("lowest unpaired", l)
a.set_xlim(0, .085); a.set_ylim(-.7428, -.7360); a.set_xlabel(r"lokale Steifigkeit $\rho/t$ (Mittel aus $x$ und $y$)"); a.set_ylabel("Energie pro Platz ($t$)"); a.grid(axis="y", color=GRID, lw=.7); a.set_axisbelow(True)
save(fig, "xu_energie_rho.png")
