"""Collect the small public data files code/ref/* from the raw data (data/, hg1201/ output; not in the repository). Only needed after new raw data:
the figure and example scripts read code/ref only. What is in there: code/ref/README.md. Usage: python code/make_ref.py"""
import os, sys, json, glob, re, shutil
import numpy as np
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."); REF = os.path.join(ROOT, "code", "ref"); sys.path.insert(0, os.path.join(ROOT, "code"))
P = lambda *a: os.path.join(ROOT, *a); J = lambda *a: json.load(open(P(*a))); G = lambda s: sorted(glob.glob(P(s)))
def sig(x, n=7): return [sig(y, n) for y in x] if isinstance(x, (list, tuple, np.ndarray)) else float(f"{x:.{n}g}") if isinstance(x, (float, np.floating)) else x
def dump(name, d):   # one line per entry
    b = lambda v: json.dumps(v, ensure_ascii=False)
    s = "[\n" + ",\n".join(b(r) for r in d) + "\n]\n" if isinstance(d, list) else "{\n" + ",\n".join(f"{b(k)}: {b(v)}" for k, v in d.items()) + "\n}\n"
    open(os.path.join(REF, name), "w").write(s); print(f"{name:28s} {len(s):7d} bytes")
if __name__ == "__main__":
    from smoqy_read import observables
    # DQMC, attractive model, quarter filling (n = 0.5): uniform (rho_s0) and transverse (rho_s) stiffness; n = 7/8: uniform, x and y
    r = [json.loads(l) for l in open(P("data/stage2b/combined.jsonl"))]
    dump("dqmc_n050.json", [{k: sig(x[k]) for k in ("L", "T", "n", "rho_s0", "drho_s0", "rho_s", "drho_s")} for x in sorted(r, key=lambda x: (x["L"], x["T"]))])
    r = J("data/stage3/stage3.json"); r = r if isinstance(r, list) else list(r.values())
    dump("dqmc_stage3.json", [dict(n=x["n"], Lx=x["Lx"], Ly=x["Ly"], T=sig(x["T"]), rho_x=sig(x["rho_x"][:2]), rho_y=sig(x["rho_y"][:2])) for x in r])
    # block-phase Monte Carlo of the d-wave state
    dump("dwave_mc.json", [{k: sig(x[k]) for k in ("T", "rho", "drho", "rho_MF0")} for x in sorted((json.load(open(f)) for f in G("data/dwmc/bm48b4_T*.json")), key=lambda x: x["T"])])
    shutil.copyfile(P("data/nqs/v3060t/twists.txt"), os.path.join(REF, "xu_twists.txt"))   # the 10 twists of the Xu point, 12x12
    # DQMC example 4x2
    o = {}
    for f in G("data/tut_dqmc/ahm_*"):
        b, dt = re.search(r"_b([\d.]+)_dt([\d.]+)-", f).groups(); x = observables(f); o[f"{float(b)} {float(dt)}"] = {k: sig(np.atleast_1d(x[k]).tolist()) for k in ("sgn", "n", "docc", "kin_x", "Ps", "LamL", "LamT")}
    dump("dqmc_4x2.json", o)
    # NQS example 4x4
    o = {}
    for t in ("A0", "slater", "A0.1", "A0.2"):
        x = J(f"data/nqs/tut44/ex_{t}.json"); m = re.search(r"current <dH/dA_x> = (\S+)", open(P(f"data/nqs/tut44/ex_{t}.out")).read())
        o[t] = dict(E=sig(x["E"]), dE=sig(x["dE"]), current=float(m.group(1)) if m else None, hist=sig(x["hist"], 8))
    dump("nqs_4x4.json", o)
    # VAFQMC, attractive 8x8 positive control: E against twist and pair winding
    dump("vafqmc_control.json", sorted(({"tsx": float(x["tsx"]), "wind": x["wind"][0], "E": sig(x["E"]), "dE": sig(x["dE"], 3)} for x in (json.load(open(f)) for f in G("data/nqs/v3060t/run/pc_s*_n*.json"))), key=lambda x: (x["tsx"], x["wind"])))
    # DFT bands of HgBa2CuO4 around E_F and the one-band Wannier functions (window A wrong, B right), energies relative to E_F
    ef = float(re.search(r"the Fermi energy is\s+([-\d.]+)", open(P("hg1201/scf.out")).read()).group(1)); d = np.loadtxt(P("hg1201/bands.dat.gnu")); br = np.where(np.diff(d[:, 0]) < 0)[0] + 1
    k = np.split(d[:, 0], br); e = np.split(d[:, 1] - ef, br); assert all(len(x) == len(k[0]) and np.allclose(x, k[0]) for x in k); w = {l: np.loadtxt(P(f"hg1201/scan_{l}/hg1201_band.dat")) for l in "AB"}
    dump("struktur_baender.json", {"EF_eV": ef, "k": k[0].tolist(), "dft": [np.round(x, 4).tolist() for x in e if x.max() > -3.3 and x.min() < 3.9],
                                   **{f"wannier_{l}": [np.round(x[:, 0] / x[:, 0].max(), 5).tolist(), np.round(x[:, 1] - ef, 4).tolist()] for l, x in w.items()}})
    # trained states (input for --init)
    os.makedirs(os.path.join(REF, "params"), exist_ok=True)
    for f, t in (("data/nqs/v3060t/run/xc.pkl", "xc.pkl"), ("data/nqs/v3060d/run/xcA.pkl", "xcA.pkl"), ("data/nqs/v3060t/run/xc2n_n.pkl", "xc2n_n.pkl"), ("data/nqs/v3060t/run/xb.pkl", "xb.pkl"), ("data/nqs/v3090x/run/xsn.pkl", "xsn.pkl"),
                 ("data/nqs/v3090x/run/xsb.pkl", "xsb.pkl"), ("data/nqs/v3060t/run/a88b.pkl", "a88b.pkl"), ("data/nqs/tut44/ex_A0.mpack", "ex_A0.mpack")): shutil.copyfile(P(f), os.path.join(REF, "params", t))
