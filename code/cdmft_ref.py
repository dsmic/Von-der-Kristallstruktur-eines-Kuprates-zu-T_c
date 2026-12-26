"""Numbers behind the figures of notes/tutorial_cluster_dmft.md: evaluates the stored cluster DMFT solutions (not in the repository; made by runs/i9/run_cdmft_wfit.sh, run_dca.sh and runs/v3060f) and writes
code/ref/cdmft.json. Usage: python code/cdmft_ref.py"""
import os, json, re
import numpy as np, cdmft as c, cdmft_rho as d
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."); C = os.path.join(ROOT, "data", "cdmft"); V = os.path.join(ROOT, "data", "nqs", "v3060f", "run"); REF = os.path.join(ROOT, "code", "ref", "cdmft.json"); W = np.geomspace(.01, 6, 60)
def point(f, fields=(.01,)):
    r = json.load(open(f)); Sf = d.sigma(r); n, cc, _ = c.density(Sf, r["tp"], r["tpp"], r["mu"], 64, 200); S = Sf(1j * W); h = r["hist"][-1]
    return dict(tp=r["tp"], tpp=r["tpp"], x=r["x"], n=n, cc=cc, double=h["double"], fit=h["fit"], rho=float(d.adaptive(r)[-1]), rhoA={str(A): float(d.finite_field(r, A)) for A in fields}, Z=[float(1 / (1 - S[K, 0, 0, 0].imag / W[0])) for K in range(3)], imS=[S[K, :, 0, 0].imag.tolist() for K in range(3)], San=S[2, :, 0, 1].real.tolist())
if __name__ == "__main__":
    old = json.load(open(REF)) if os.path.exists(REF) else {}; O = {"w": W.tolist(), "mixing": old.get("mixing"), "grid": old.get("grid"), "b16": {}, "b24": {}, "fit": {}, "dca16": {}, "dca24": {}}; F = (.03, .01, .003, .001)
    for s in ("wa", "wb", "hg", "xu"):
        for x in ("125", "160"): O["b16"][f"{s}_{x}"] = point(f"{C}/wfit/{s}{x}_wang.json", F if s + x == "wb125" else (.01,)); print(s, x, {k: O["b16"][f"{s}_{x}"][k] for k in ("rho", "rhoA", "cc", "n")}, flush=True)
    for k, f in (("wa_125", "wa_125_b24"), ("wb_125", "wb_125_b24f"), ("wb_160", "wb_160_b24w"), ("hg_125", "hg_125_b24w"), ("xu_125", "xu_125_b24w")): O["b24"][k] = point(f"{V}/{f}.json", F if k in ("wb_125", "hg_125") else (.01,)); print("24", k, {q: O["b24"][k][q] for q in ("rho", "rhoA", "cc", "n")}, flush=True)
    for l in open(f"{C}/fit/rho.txt"): m = re.search(r"fit/(\w\w)_wp([\d.]+)_wc(\d)\.json.*?rho ([\d.]+)", l); O["fit"].setdefault(m[1], {})[f"{m[2]} {m[3]}"] = float(m[4])
    for l in open(f"{C}/dca/dca.log"):
        m = re.match(r"(\w+): .*rho ([\d.-]+)  \(diamagnetic ([\d.]+), bulk ([\d.-]+), strips ([+\d.-]+)\)  pair amplitude per bond ([+\d.-]+)", l)
        if m: O["dca16"][m[1]] = dict(zip(("rho", "dia", "bulk", "strips", "cc"), map(float, m.groups()[1:])))
    for k in ("hg", "xu", "wa"):
        f = f"{V}/dca_{k}_b24.out"
        if os.path.exists(f):
            m = re.findall(r"rho ([\d.-]+)  \(diamagnetic ([\d.]+), bulk ([\d.-]+), strips ([+\d.-]+)\)  pair amplitude per bond ([+\d.-]+)", open(f).read())
            if m: O["dca24"][k] = dict(zip(("rho", "dia", "bulk", "strips", "cc"), map(float, m[-1])))
    json.dump(O, open(REF, "w")); print({k: v["rho"] for k, v in O["dca16"].items()})
