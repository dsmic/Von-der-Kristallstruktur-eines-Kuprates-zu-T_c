"""Energy gain by pairing at fixed 126 electrons (runs/v3060e/next.sh): paired state (hb, tr35) against the unpaired states (hn: trained equally long; hbn, xtr35_n: parameters of the paired state with the
pairing removed), per site, twist by twist. Usage: python hgpair_ana.py DIR"""
import sys, os, json, glob
import numpy as np
D = sys.argv[1]; N = 144
def get(s): return {os.path.basename(f)[len(s) + 1:-5]: (lambda r: (r["E"] / N, r["dE"] / N, r["sign"], r.get("pair")))(json.load(open(f))) for f in sorted(glob.glob(f"{D}/{s}_*_*.json")) if os.path.basename(f)[len(s) + 1:].replace(".json", "").replace("_", "").replace(".", "").replace("-", "").isdigit()}
for nm, p, us in (("Hg (t' -0.19, t'' 0.18)", "hb", ("hm", "hbn", "hn")), ("control: Xu point", "tr35", ("xtr35_n",))):
    P = get(p); print(nm)
    for u in us:
        U = get(u); T = [t for t in P if t in U]; g = []
        for t in T: d, e = U[t][0] - P[t][0], np.hypot(U[t][1], P[t][1]); g.append((d, e, t)); print(f"  {u:8s} twist {t:14s} E/N paired {P[t][0]:.5f}({P[t][1]:.5f}) <s> {P[t][2]:.2f}  unpaired {U[t][0]:.5f}({U[t][1]:.5f}) <s> {U[t][2]:.2f}  gain {d:+.5f}({e:.5f})")
        for lab, S in (("all twists", g), ("without the closed shell (0, 0)", [x for x in g if x[2] != "0_0"])):
            if S and (lab == "all twists" or len(S) < len(g)): print(f"  {u:8s} mean gain, {lab}: {np.mean([x[0] for x in S]):+.5f}({np.sqrt(sum(x[1] ** 2 for x in S)) / len(S):.5f}) from {len(S)} twists")
    for t, v in P.items():
        if v[3]: print(f"  P_d {t}: " + " ".join(f"({k}) {a:.4f}({b:.4f})" for k, (a, b) in v[3].items() if k in ("0,5", "0,6", "5,0", "6,0")))
