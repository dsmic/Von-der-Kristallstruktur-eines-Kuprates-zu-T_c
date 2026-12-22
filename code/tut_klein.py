"""Small exact examples for notes/tutorial_nqs.md (two sites) and notes/tutorial_vafqmc.md (one site, eight sites). Seconds, numpy/scipy only.
  1. two sites, one electron of each spin, wave function with a single parameter g (amplitude 1: apart, g: on the same site): local energies, energy, variance; the same
     energy from Metropolis sampling, and gradient descent from g = 1
  2. one site: the average over the auxiliary field s = +-1 gives back the repulsion
  3. eight sites (4x2 torus), 3+3 electrons: exact projection exp(-tau H) of the free Slater determinant, and n layers exp(-a_l K) exp(-b_l U D) with optimised a_l, b_l
Usage: python code/tut_klein.py [--fig]     --fig -> notes/fig/{nqs_zweiplatz,vafqmc_projektion}.png"""
import os, sys, itertools
import numpy as np
from scipy.optimize import minimize
U = 8.0

# ---------------------------------------------------------------- 1. two sites
def two_sites(g):
    e = np.array([-2 * g, U - 2 / g]); p = np.array([1, g * g]) / (1 + g * g)          # local energies (apart, together), probabilities
    return e, p @ e, p @ (e - p @ e)**2, p[1]
def sample(g, n=20000, seed=1):
    """Metropolis: one electron hops to the other site, accepted with min(1, |psi(x')/psi(x)|^2); returns the mean local energy, its error and its log-derivative data"""
    r = np.random.default_rng(seed); x = 0; el, O = np.empty(n), np.empty(n)            # x = 0: apart, 1: together (every hop changes one into the other)
    for i in range(n):
        if r.random() < min(1, (g * g if x == 0 else 1 / (g * g))): x = 1 - x
        el[i] = -2 * g if x == 0 else U - 2 / g; O[i] = 0 if x == 0 else 1 / g           # O = d log psi / d g
    return el.mean(), el.reshape(100, -1).mean(1).std(ddof=1) / 10, 2 * np.mean((el - el.mean()) * O), np.mean((O - O.mean())**2)
def train(g=1.0, steps=12, lr=.06):
    h = []
    for i in range(steps): e, de, f, S = sample(g, 4000, i); h.append((g, e, de)); g -= lr * (f / 2) / (S + 1e-3)     # stochastic reconfiguration with one parameter
    return h, g

# ---------------------------------------------------------------- 3. eight sites
def eight(Lx=4, Ly=2, Ne=3):
    N = Lx * Ly; h = np.zeros((N, N))
    for x in range(Lx):
        for y in range(Ly):
            i = x + Lx * y
            for j in ((x + 1) % Lx + Lx * y, x + Lx * ((y + 1) % Ly)): h[i, j] -= 1; h[j, i] -= 1      # torus: the two y bonds of a pair add up to 2t
    C = list(itertools.combinations(range(N), Ne)); ix = {c: k for k, c in enumerate(C)}; K = np.zeros((len(C),) * 2); occ = np.zeros((len(C), N))
    for k, c in enumerate(C):
        occ[k, list(c)] = 1
        for p, i in enumerate(c):
            for j in range(N):
                if h[j, i] and j not in c:
                    l = list(c); l[p] = j; sg = np.prod([1 if l[u] < l[v] else -1 for u in range(Ne) for v in range(u + 1, Ne)]); K[ix[tuple(sorted(l))], k] += sg * h[j, i]
    e, v = np.linalg.eigh(h); phi = np.array([np.linalg.det(v[list(c), :Ne]) for c in C]); return K, occ @ occ.T, np.outer(phi, phi), e, N
def projection():
    K, D, P0, lev, N = eight(); ek, vk = np.linalg.eigh(K); n = len(K); H = np.kron(K, np.eye(n)) + np.kron(np.eye(n), K) + np.diag(U * D.ravel()); w, V = np.linalg.eigh(H); c = V.T @ P0.ravel()
    ta = np.linspace(0, 3, 301); q = [c**2 * np.exp(-2 * t * (w - w[0])) for t in ta]; E = np.array([(x * w).sum() / x.sum() for x in q])
    do = lambda P: (P**2 * D).sum() / (P**2).sum() / N; docc = np.array([do((V @ (c * np.exp(-t * (w - w[0])))).reshape(n, n)) for t in ta])
    en = lambda P: (2 * np.sum(P * (K @ P)) + U * np.sum(D * P * P)) / np.sum(P * P)       # P(up, down) symmetric: both spins hop equally
    def state(x):
        P = P0
        for a, b in x.reshape(-1, 2):
            X = (vk * np.exp(-a * ek)) @ vk.T; P = X @ (np.exp(-b * U * D) * P) @ X.T; P = P / np.linalg.norm(P)
        return P
    R = {}
    for m in (1, 2, 3, 4):
        s = np.tile([.5 / m, .5 / m], m); best = min((minimize(lambda x: en(state(x)), s * f, method="BFGS") for f in (1, .5)), key=lambda r: r.fun); P = state(best.x)
        R[m] = dict(plain=en(state(s)), E=best.fun, docc=do(P), x=best.x.round(3).tolist())
    return dict(E0=w[0], gap=w[1] - w[0], ta=ta, E=E, docc=docc, layers=R, levels=lev)

if __name__ == "__main__":
    print("two sites, U = 8:      g   E_loc apart  E_loc together   energy  variance  double occ. | sampled energy")
    gs = (np.sqrt(U * U / 4 + 4) - U / 2) / 2
    for g in (1.0, .5, gs, .1): e, E, var, d = two_sites(g); s = sample(g); print(f"                   {g:6.3f}  {e[0]:9.3f}  {e[1]:13.3f}  {E:8.3f}  {var:8.3f}  {d:10.3f}   | {s[0]:.3f} +- {s[1]:.3f}")
    h, g = train(); print("training from g = 1:  g =", " ".join(f"{x[0]:.3f}" for x in h), f"-> {g:.3f}   (exact {gs:.3f})")
    dt = .125; lam = np.arccosh(np.exp(dt * U / 2)); print(f"\none site, dtau = {dt}, lambda = {lam:.3f}: average over the field against exp(-dtau U n_up n_dn)")
    for u, d in ((0, 0), (1, 0), (0, 1), (1, 1)): print(f"   n_up {u} n_dn {d}:  {.5 * np.exp(-dt * U * (u + d) / 2) * sum(np.exp(lam * s * (u - d)) for s in (1, -1)):.4f}   {np.exp(-dt * U * u * d):.4f}")
    p = projection(); f = lambda E: 100 * (p["E"][0] - E) / (p["E"][0] - p["E0"]); i = int(np.argmin(abs(p["ta"] - .5)))
    print(f"\neight sites, 3+3, U = 8: exact {p['E0']:.4f} (gap {p['gap']:.3f}); free levels {p['levels'].round(2).tolist()}")
    for t in (0, .1, .25, .5, 1, 2, 3): j = int(np.argmin(abs(p["ta"] - t))); print(f"   projection tau {t:4.2f}:  E = {p['E'][j]:8.4f}  ({f(p['E'][j]):5.1f} % of the gain)  double occupancy {p['docc'][j]:.4f}")
    for m, r in p["layers"].items(): print(f"   {m} layer(s): equal steps, tau 0.5: E = {r['plain']:8.4f};  optimised: E = {r['E']:8.4f} ({f(r['E']):5.1f} %)  double occupancy {r['docc']:.4f}   a, b = {r['x']}")
    if "--fig" in sys.argv:
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
        BLUE, ORANGE, AQUA, TXT, TXT2, GRID = "#257de0", "#f47230", "#00b894", "#1f1f1f", "#6b6b6b", "#e6e6e6"; OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "notes", "fig")
        plt.rcParams.update({"font.size": 10, "axes.edgecolor": TXT2, "axes.labelcolor": TXT, "xtick.color": TXT2, "ytick.color": TXT2, "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 160, "figure.facecolor": "white"})
        fig, (a, b) = plt.subplots(1, 2, figsize=(10.4, 3.9), gridspec_kw={"wspace": .24}); G = np.linspace(.06, 1.08, 300); Z = [two_sites(x) for x in G]
        a.plot(G, [z[0][0] for z in Z], color=BLUE, lw=2.2); a.plot(G, [z[0][1] for z in Z], color=ORANGE, lw=2.2); a.axvline(gs, color=TXT2, lw=1, ls=":"); a.set_ylim(-7, 7)
        a.text(.62, -2.6, "Elektronen getrennt", color=TXT, fontsize=9.5); a.text(.62, 3.3, "beide auf einem Platz", color=TXT, fontsize=9.5); a.set_ylabel(r"lokale Energie ($t$)"); a.text(gs + .02, 6.1, "beide gleich:\nGrundzustand", color=TXT2, fontsize=9, va="center")
        b.plot(G, [z[1] for z in Z], color=TXT, lw=2.2); b.axvline(gs, color=TXT2, lw=1, ls=":"); b.axhline(two_sites(gs)[1], color=TXT2, lw=1, ls="--"); b.text(1.08, two_sites(gs)[1] - .07, "exakt", color=TXT2, fontsize=9, ha="right", va="top")
        b.errorbar([x[0] for x in h], [x[1] for x in h], [x[2] for x in h], fmt="o", color=BLUE, ms=7, mec="white", mew=1, zorder=4); b.set_ylabel("Energie ($t$)"); b.set_ylim(-.8, 2.4); b.text(.93, 1.93, "Start", color=TXT, fontsize=9.5, ha="right")
        for q in (a, b): q.set_xlabel("$g$ (Amplitude für beide auf einem Platz)"); q.set_xlim(.05, 1.1); q.grid(axis="y", color=GRID, lw=.7)
        fig.savefig(os.path.join(OUT, "nqs_zweiplatz.png"), bbox_inches="tight"); plt.close(fig)
        fig, (a, b) = plt.subplots(1, 2, figsize=(10.4, 3.9), gridspec_kw={"wspace": .24}); m = p["ta"] <= 1.0
        a.plot(p["ta"][m], p["E"][m], color=BLUE, lw=2.4); a.axhline(p["E0"], color=TXT2, lw=1, ls="--"); a.text(1.0, p["E0"] - .08, "exakt", color=TXT2, fontsize=9, ha="right", va="top"); a.axvline(.5, color=TXT2, lw=1, ls=":"); a.text(.52, -7.6, "unsere\nProjektionsdauer", color=TXT2, fontsize=9)
        a.plot(0, p["E"][0], "o", color=BLUE, ms=7, clip_on=False, zorder=4); a.text(.03, p["E"][0], "Start: unabhängige Elektronen", color=TXT, fontsize=9.5, va="center"); a.set_xlabel(r"Dauer der Projektion $\tau$ ($1/t$)"); a.set_ylabel("Energie ($t$)"); a.set_xlim(0, 1.0); a.set_title("Exakter Filter", fontsize=11, color=TXT, loc="left")
        x = np.arange(1, 5); b.plot(x, [p["layers"][k]["plain"] for k in x], "s-", color=ORANGE, ms=7, lw=1.8); b.plot(x, [p["layers"][k]["E"] for k in x], "o-", color=BLUE, ms=7, lw=1.8); b.axhline(p["E0"], color=TXT2, lw=1, ls="--")
        b.text(2.12, -8.35, "gleich lange Schritte, $\\tau=0.5$", color=TXT, fontsize=9.5); b.text(2.0, -10.35, "Schritte frei eingestellt (VAFQMC)", color=TXT, fontsize=9.5); b.set_xticks(x); b.set_xlabel("Zahl der Schichten"); b.set_ylabel("Energie ($t$)"); b.set_title("In Schritte zerlegt", fontsize=11, color=TXT, loc="left")
        for q in (a, b): q.set_ylim(-11.1, -6.6); q.grid(axis="y", color=GRID, lw=.7)
        fig.savefig(os.path.join(OUT, "vafqmc_projektion.png"), bbox_inches="tight"); plt.close(fig)
