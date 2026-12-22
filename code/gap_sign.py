"""Sign <s> vs free single-particle gap at the Fermi level per twist (Xu point, 12x12 and 16x8, fixed trained parameters).
Run from data/nqs: python ../../code/gap_sign.py. Result 21.12.2026: no significant correlation (Spearman |r| <= 0.45, p >= 0.07)."""
import json, glob, re, numpy as np
from scipy.stats import spearmanr, pearsonr
def levels(Lx, Ly, tx, ty, tp=-0.2):
    kx = (2*np.pi*np.arange(Lx) + 2*np.pi*tx)/Lx; ky = (2*np.pi*np.arange(Ly) + 2*np.pi*ty)/Ly
    KX, KY = np.meshgrid(kx, ky); e = -2*(np.cos(KX)+np.cos(KY)) - 4*tp*np.cos(KX)*np.cos(KY)
    return np.sort(e.ravel())
rows = []
for d, L, N, pats in [("v3060t/run", (12,12), 63, {"BCS": ["xb_", "xbr_"], "BCS-T": ["xbT_"], "normal": ["xn_", "xnr_"], "normal-T": ["xnT_"]}),
                      ("v3090x/run", (16,8), 56, {"BCS": ["yb_", "ybr_"], "normal": ["yn_", "ynr_"]})]:
    for kind, pp in pats.items():
        for p in pp:
            dd = d if not kind.endswith("-T") else "vtrans/run"
            for f in glob.glob(f"{dd}/{p}[0-9]*.json"):
                m = re.search(r"_(-?[0-9.]+)_(-?[0-9.]+)\.json$", f)
                if not m or "nocenter" in f: continue
                tx, ty = float(m.group(1)), float(m.group(2))
                j = json.load(open(f)); s = j.get("sign")
                if s is None or s != s: continue
                e = levels(*L, tx, ty); gap = e[N] - e[N-1]
                dos = np.sum(np.abs(e - 0.5*(e[N]+e[N-1])) < 0.1)    # levels within +-0.1 of the Fermi midpoint
                rows.append((f"{L[0]}x{L[1]}", kind.replace("-T",""), tx, ty, gap, dos, s, j["E"]/(L[0]*L[1])))
import collections
G = collections.defaultdict(list)
for r in rows: G[(r[0], r[1])].append(r)
for k, v in sorted(G.items()):
    g = np.array([r[4] for r in v]); s = np.array([r[6] for r in v]); n = np.array([r[5] for r in v])
    rs, ps = spearmanr(g, s); rd, pd = spearmanr(n, s)
    print(f"{k[0]} {k[1]:7s} n={len(v):2d}  <s> {s.mean():.3f} (min {s.min():.3f} max {s.max():.3f})  gap {g.min():.3f}..{g.max():.3f}  "
          f"Spearman(gap,s) {rs:+.2f} (p {ps:.2f})  Spearman(levels+-0.1,s) {rd:+.2f} (p {pd:.2f})")
print()
for k in [("12x12","BCS"),("12x12","normal"),("16x8","BCS"),("16x8","normal")]:
    agg = collections.defaultdict(list)
    for r in G[k]: agg[(r[2], r[3])].append(r)
    print(k, "per twist: (tx,ty) gap levels  mean<s>")
    for tw, v in sorted(agg.items(), key=lambda x: x[1][0][4]):
        print(f"   {tw}  {v[0][4]:.3f}  {v[0][5]:2d}  {np.mean([r[6] for r in v]):.3f}  ({len(v)} evals)")
