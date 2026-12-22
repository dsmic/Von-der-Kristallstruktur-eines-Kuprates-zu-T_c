"""Sign <s> vs particle-number variance <dN^2> (and <N>, |D0|) of the trained BCS state phi_MF, for all Nambu evaluations.
Var N = N_s - Tr((Q P)^2), P = phi phi^+, Q = diag(+1 up, -1 down-hole). Run from data/nqs: python ../../code/dn2_sign.py (CPU, ~1 min)."""
import os, sys, json, glob, pickle, re
os.environ["JAX_PLATFORMS"] = "cpu"
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "vafqmc"))
import numpy as np, jax, jax.numpy as jnp
jax.config.update("jax_enable_x64", True)
import vafqmc_nambu as vn
from scipy.stats import spearmanr
dirs = ["box1219", "v3080c/run", "v3080d/run", "box_ps", "v3060t/run", "v3090x/run", "vtrans/run"]
cache = {}; rows = []
for d in dirs:
    for f in sorted(glob.glob(f"{d}/*.json")):
        j = json.load(open(f))
        if not ("E_H" in j or "projected" in j): continue
        s = j.get("sign")
        if s is None or s != s: continue
        pk = f[:-5] + ".pkl"
        if not os.path.exists(pk) or "pc_" in os.path.basename(f) or j["U"] < 0: continue
        P = pickle.load(open(pk, "rb"))
        if "alpha0" not in P: continue
        Lx, Ly = j["Lx"], j["Ly"]; Ns = Lx * Ly
        tsx, tsy = j.get("tsx", 0.0) or 0.0, j.get("tsy", 0.0) or 0.0; wind = tuple(j.get("wind", [0, 0]))
        key = (Lx, Ly, j["Nup"] + j["Ndn"], j["U"], j["L"], j["tau"], j["tp"], j["tpp"], j["apbcx"], tsx, tsy, wind, j.get("stripe", 0), j.get("stripe_dir", "x"))
        if key not in cache:
            TW = (2 * np.pi * tsx / Lx, 2 * np.pi * tsy / Ly)
            _, B = vn.nambu_builder(Lx, Ly, key[2], j["U"], j["L"], j["tau"], j["tp"], j["tpp"], j["apbcx"], TW[0], Ay=TW[1], wind=wind,
                                    stripe=key[12], stripe_dir=key[13])
            cache[key] = B
        p = cache[key](jax.tree_util.tree_map(jnp.asarray, P))
        phi = np.asarray(p["phi"]) + 1j * np.asarray(p["phi_i"])
        Pm = phi @ phi.conj().T; q = np.r_[np.ones(Ns), -np.ones(Ns)]
        QP = q[:, None] * Pm
        Nm = Ns + np.trace(QP).real; var = Ns - np.trace(QP @ QP).real
        dd0 = float(np.asarray(P["alpha0"])[4]) if np.asarray(P["alpha0"]).size > 4 else 0.0
        rows.append((f, f"{Lx}x{Ly}", j["U"], j.get("projected", "-"), Nm, var, abs(dd0), s))
print(f"{'run':42s} {'cl':6s} {'U':>3s} {'N0':>4s} {'<N>':>7s} {'var N':>7s} {'|D0|':>6s} {'<s>':>6s}")
for r in rows: print(f"{r[0][:42]:42s} {r[1]:6s} {r[2]:3.0f} {str(r[3]):>4s} {r[4]:7.2f} {r[5]:7.3f} {r[6]:6.3f} {r[7]:6.3f}")
v = np.array([r[5] for r in rows]); s = np.array([r[7] for r in rows])
print("all: Spearman(var N, <s>) = %+.2f (p %.1e), n = %d" % (*spearmanr(v, s), len(rows)))
for cl in sorted(set(r[1] + " U%g" % r[2] for r in rows)):
    sel = [r for r in rows if r[1] + " U%g" % r[2] == cl]
    if len(set(round(r[5], 3) for r in sel)) > 2:
        print(cl, "Spearman %+.2f (p %.2f) n %d" % (*spearmanr([r[5] for r in sel], [r[7] for r in sel]), len(sel)))
print("\n--- paired states only (var N > 1), U = 8, excluding technical runs (dB psample) ---")
for cl in ["12x12", "16x8"]:
    sel = [r for r in rows if r[1] == cl and r[2] == 8 and r[5] > 1 and "/dB" not in r[0] and "xs" not in r[0] and "ys" not in r[0]]
    N0 = {"12x12": 126, "16x8": 112}[cl]
    v = np.array([r[5] for r in sel]); dN = np.array([abs(r[4] - N0) for r in sel]); s = np.array([r[7] for r in sel])
    w = np.exp(-dN**2 / (2 * v)) / np.sqrt(2 * np.pi * v)
    print(f"{cl}: n={len(sel)}  var {v.min():.1f}..{v.max():.1f}  |<N>-N0| {dN.min():.1f}..{dN.max():.1f}  <s> {s.min():.3f}..{s.max():.3f}")
    for name, x in [("var N", v), ("|<N>-N0|", dN), ("Gauss weight P(N0)", w)]:
        print(f"    Spearman({name}, <s>) = %+.2f (p %.3f)" % spearmanr(x, s))
