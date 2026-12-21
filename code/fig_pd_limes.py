"""P_d scales on finite clusters vs. a Xu-et-al.-sized condensate, and how the L -> infinity limit separates them.
Free-fermion P_d(r) (our convention: D_i = 1/2 sum_delta s_delta w b_{i,i+delta}, b = (c_up c_dn - c_dn c_up)/sqrt2,
P_d(r) = (1/N) sum_i <D+_i D_{i+r}>; Wick: <b+_ab b_cd> = G_ac G_bd + G_ad G_bc) on closed-shell L x L clusters,
boundary gauge as in vafqmc.pair_spec. Condensate: P_d(inf) = |<D>|^2 = 4 Delta_d^2 (Xu et al. Delta_ij = b_ij, bond average).
Usage: python code/fig_pd_limes.py -> notes/fig/pd_*.png"""
import os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "vafqmc"))
from vafqmc import hopping

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "notes", "fig")
BLUE, ORANGE, AQUA, YELLOW, MAG = "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"
TXT, TXT2, GRID, BAND = "#1f1f1f", "#6b6b6b", "#e6e6e6", "#c9b3f2"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": TXT2, "axes.labelcolor": TXT, "xtick.color": TXT2, "ytick.color": TXT2,
                     "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 160, "figure.facecolor": "white"})
DD = 0.017; DDlo, DDhi = 0.014, 0.020                       # Xu et al. 2024, U 8, t' -0.2, delta 1/8 (hole): 0.017(3)
PL, PLlo, PLhi = 4 * DD ** 2, 4 * DDlo ** 2, 4 * DDhi ** 2


def free_pd(L, Nsp, tp, tpp, apbcx, apbcy, rs):
    h = hopping(L, L, tp, tpp, apbcx=apbcx, apbcy=apbcy)
    e, V = np.linalg.eigh(h); gap = e[Nsp] - e[Nsp - 1]
    Vo = V[:, :Nsp]; G = (Vo.conj() @ Vo.T).real if not np.iscomplexobj(V) else (Vo.conj() @ Vo.T)   # G[a, c] = <c+_a c_c>
    N = L * L; x = np.arange(N) % L; y = np.arange(N) // L
    site = lambda xx, yy: (xx % L) + L * (yy % L)
    nb = []
    for dx, dy, s in ((1, 0, 1.0), (-1, 0, 1.0), (0, 1, -1.0), (0, -1, -1.0)):
        w = np.ones(N)
        if apbcx and dx: w *= (-1.0) ** ((x + dx) // L)
        if apbcy and dy: w *= (-1.0) ** ((y + dy) // L)
        nb.append((site(x + dx, y + dy), s * w))
    out = {}
    for (rx, ry) in rs:
        j = site(x + rx, y + ry)
        wr = np.ones(N)                                         # boundary sign of the displacement (gauge covariance)
        if apbcx: wr *= (-1.0) ** ((x + rx) // L)
        if apbcy: wr *= (-1.0) ** ((y + ry) // L)
        tot = 0.0
        for (b, sb) in nb:
            for (d, sd) in nb:
                jd = d[j]; sdj = sd[j]
                tot = tot + np.sum(sb * sdj * wr * wr * (G[np.arange(N), j] * G[b, jd] + G[np.arange(N), jd] * G[b, j]))
        out[(rx, ry)] = 0.25 * tot / N
    return out, gap


def pd_k(L, Nsp, tp, tpp, shift, rs):
    """translation-invariant free P_d(0, r) in k space; shift = (sx, sy) twist in units of 2 pi / L (0.5 = APBC); gauge covariant
    (Wilson line removed): occupations from eps(k_m + shift), Fourier phases with the untwisted k_m."""
    m = 2 * np.pi * np.arange(L) / L
    KX, KY = np.meshgrid(m, m, indexing="ij")
    qx, qy = KX + 2 * np.pi * shift[0] / L, KY + 2 * np.pi * shift[1] / L
    e = -2 * (np.cos(qx) + np.cos(qy)) - 4 * tp * np.cos(qx) * np.cos(qy) - 2 * tpp * (np.cos(2 * qx) + np.cos(2 * qy))
    order = np.argsort(e.ravel(), kind="stable"); n = np.zeros(L * L); n[order[:Nsp]] = 1.0; n = n.reshape(L, L)
    Gr = np.fft.ifft2(n).conj() * 1.0      # G(r) = (1/N) sum_k n_k e^{i k r}  (indexing [rx, ry])
    Gr = np.real_if_close(np.fft.fft2(n) / (L * L))
    g = lambda rx, ry: Gr[rx % L, ry % L]
    nb = ((1, 0, 1.0), (-1, 0, 1.0), (0, 1, -1.0), (0, -1, -1.0))
    out = {}
    for (rx, ry) in rs:
        t = 0.0
        for (ax_, ay_, sa) in nb:
            for (bx_, by_, sb) in nb:
                t += sa * sb * (g(rx, ry) * g(rx + bx_ - ax_, ry + by_ - ay_) + g(rx + bx_, ry + by_) * g(rx - ax_, ry - ay_))
        out[(rx, ry)] = float(np.real(0.25 * t))
    return out


def closed_shell(L, ntarget, tp, tpp):
    best = None
    for bc in ((False, False), (True, False)):          # y stays periodic (plateau window along y)
        e = np.linalg.eigvalsh(hopping(L, L, tp, tpp, apbcx=bc[0], apbcy=bc[1]))
        for Nsp in range(int(0.4 * L * L), int(0.47 * L * L) + 1):
            g = e[Nsp] - e[Nsp - 1]
            if g < 1e-3: continue
            d = abs(2 * Nsp / (L * L) - ntarget)
            if d < 0.025 and (best is None or d < best[0] - 1e-9 or (abs(d - best[0]) < 1e-9 and g < best[3])):
                best = (d, bc, Nsp, g)
    return best


if __name__ == "__main__":
    # check against pd_wick / measured: 12x12 APBC-x 58/spin t' 0
    chk, g = free_pd(12, 58, 0.0, 0.0, True, False, [(0, 6), (0, 4)])
    print("12x12 APBC-x 58 free: P_d(0,6) %.5f (pd_wick 0.00169-0.00174), (0,4) %.5f, gap %.3f" % (chk[(0, 6)], chk[(0, 4)], g))
    ck = pd_k(12, 58, 0.0, 0.0, (0.5, 0.0), [(0, 6), (0, 4)]); print("k-space check: (0,6) %.5f (0,4) %.5f" % (ck[(0, 6)], ck[(0, 4)]))

    # ---------------- Fig 1: P_d(r) on 12x12, measured states vs. Xu-sized plateau ----------------
    r = np.arange(3, 7)
    data = {  # P_d(0, r), r = 2..6 (VAFQMC, U 4, t' 0)
        "offene Schale, Δ₀ = 0.02 fest (PBC 60+60)": ([0.00579, 0.00455, 0.00439, 0.00437], ORANGE, "o"),
        "offene Schale, trainiertes \"SC\" (R1, PBC; Mittel x/y)": ([np.nan, 0.00237, 0.00219, 0.00216], YELLOW, "s"),
        "geschlossene Schale, kanonisch (APBC-x 58+58)": ([-0.00181, 0.00113, 0.00126, 0.00134], BLUE, "D"),
        "geschlossene Schale, Paarung frei (c2n_sc)": ([-0.00059, 0.00191, 0.00210, 0.00206], AQUA, "^"),
    }
    fr, _ = free_pd(12, 58, 0.0, 0.0, True, False, [(0, k) for k in r])
    fig, ax = plt.subplots(figsize=(7.8, 5.6))
    ax.axhspan(PLlo, PLhi, color=BAND, alpha=0.55, lw=0, zorder=0)
    ax.axhline(PL, color="#6a4ce2", lw=1.6, zorder=1)
    ax.text(4.05, 0.00045, "Plateau eines Kondensats mit $\\Delta_d = 0.017(3)$ (Xu et al. 2024,\nU = 8, t' = −0.2, δ = 1/8): $P_d(\\infty) = 4\\Delta_d^2$", fontsize=8.5, color=TXT, va="center")
    ax.plot(r, [fr[(0, k)] for k in r], color=TXT2, ls="--", lw=1.6, marker="o", mfc="white", ms=5, label="freies Gas, geschlossene Schale (APBC-x 58)")
    for lab, (v, c, m) in data.items():
        ax.plot(r, v, color=c, lw=2, marker=m, ms=6, mec="white", label=lab)
    ax.axhline(0, color=TXT2, lw=0.6)
    ax.set_ylim(-0.0025, 0.0062); ax.set_xticks(r); ax.set_xlabel("Abstand r (entlang y) auf 12×12")
    ax.set_ylabel("$P_d(0, r)$  (unsere Konvention)")
    ax.grid(axis="y", color=GRID, lw=0.6); ax.legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=2)
    ax.set_title("12×12 (U = 4, t' = 0): Ein Kondensat dieser Stärke wäre so groß wie der Finite-Size-Untergrund", fontsize=9.5, loc="left", color=TXT)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "pd_skalen_12x12.png")); plt.close(fig)

    # ---------------- Fig 2: L -> infinity: closed shells (scattered) vs twist average (smooth), condensate stays ----------------
    rng = np.random.default_rng(7); NTW = 24
    series = [("Hg: t' = −0.19, t'' = 0.18, n = 0.84", -0.19, 0.18, 0.84, BLUE), ("Xu: t' = −0.2, n = 0.875", -0.2, 0.0, 0.875, ORANGE)]
    res = {}
    for lab, tp, tpp, nt, c in series:
        Lc, Pc, Lt, Pt, Et = [], [], [], [], []
        for L in range(8, 41, 2):
            win = [(0, ry) for ry in range(int(np.ceil(L / 4)), L // 2 + 1)]
            cs = closed_shell(L, nt, tp, tpp)
            if cs is not None:
                d, bc, Nsp, g = cs
                pv = pd_k(L, Nsp, tp, tpp, (0.5 if bc[0] else 0.0, 0.0), win)
                Lc.append(L); Pc.append(np.mean([pv[k] for k in win]))
            Nsp = int(round(nt * L * L / 2)); vals = []
            for _ in range(NTW):
                pv = pd_k(L, Nsp, tp, tpp, tuple(rng.random(2)), win); vals.append(np.mean([pv[k] for k in win]))
            Lt.append(L); Pt.append(np.mean(vals)); Et.append(np.std(vals) / np.sqrt(NTW))
            print(lab, L, "closed %.2e" % Pc[-1] if cs is not None and Lc[-1] == L else "closed  -  ", "TABC %.2e +- %.1e" % (Pt[-1], Et[-1]))
        res[lab] = tuple(np.array(v) for v in (Lc, Pc, Lt, Pt, Et)) + (c,)

    fig, axs = plt.subplots(1, 2, figsize=(11.8, 5.0))
    ax = axs[0]
    ax.axhspan(PLlo, PLhi, color=BAND, alpha=0.55, lw=0, zorder=0); ax.axhline(PL, color="#6a4ce2", lw=1.6)
    ax.text(40.5, PLhi + 6e-5, "Kondensat mit Xus Stärke: $4\\Delta_d^2$", ha="right", va="bottom", fontsize=8.5)
    for lab, (Lc, Pc, Lt, Pt, Et, c) in res.items():
        ax.plot(Lc, Pc, lw=0, marker="o", ms=5, mfc="white", mec=c, mew=1.3)
        ax.errorbar(Lt, Pt, yerr=Et, color=c, lw=1.8, marker="o", ms=4, mec="white", elinewidth=1, label=lab)
    ax.axhline(0, color=TXT2, lw=0.6)
    ax.axvspan(11, 17, color=GRID, zorder=0); ax.text(14, 0.0040, "heute\n12–16", ha="center", va="top", fontsize=8, color=TXT2)
    ax.axvspan(19, 25, color="#f3f3f3", zorder=0); ax.text(22, 0.0040, "5090?\n20–24", ha="center", va="top", fontsize=8, color=TXT2)
    from matplotlib.lines import Line2D
    hh, ll = ax.get_legend_handles_labels()
    hh += [Line2D([], [], lw=0, marker="o", mfc="white", mec=TXT2, ms=5), Line2D([], [], lw=1.8, color=TXT2, marker="o", mec="white", ms=5)]
    ll += ["einzelne geschlossene Schalen", f"Twist-Mittel ({NTW} Twists, ±1σ)"]
    ax.legend(hh, ll, frameon=False, fontsize=8, loc="upper right", bbox_to_anchor=(1.0, 0.86))
    ax.set_xlabel("Linearer Clusterumfang L (L×L), freies Gas"); ax.set_ylabel(r"$\bar P_d$ (Mittel über $L/4 \leq r \leq L/2$)")
    ax.set_xlim(9, 41); ax.set_ylim(-0.0008, 0.0042); ax.grid(axis="y", color=GRID, lw=0.5)
    ax.set_title("(a) Untergrund: geschlossene Schalen zu hoch, Twist-Mittel um null", fontsize=9.5, loc="left", color=TXT)

    ax = axs[1]
    lab0 = series[0][0]; Lc, Pc, Lt, Pt, Et, c = res[lab0]
    ax.axhspan(PLlo, PLhi, color=BAND, alpha=0.55, lw=0, zorder=0); ax.axhline(PL, color="#6a4ce2", lw=1.6)
    ax.text(1.1, PLhi + 6e-5, "hier müsste ein Supraleiter (Xu-Stärke) landen", ha="right", va="bottom", fontsize=8.5)
    for (LL, PP, EE, mfc, lb) in ((Lc, Pc, None, "white", "Metall, Serie geschlossener Schalen (Hg)"), (Lt, Pt, Et, c, "Metall, Twist-Mittel (Hg)")):
        x = (12.0 / LL) ** 2
        ax.errorbar(x, PP, yerr=EE, lw=0, marker="o", ms=5.5, mfc=mfc, mec=c, mew=1.3, color=c, elinewidth=1, label=lb)
        sel = (LL >= 12) & (LL <= 24); k, b0 = np.polyfit(x[sel], PP[sel], 1)
        xf = np.linspace(0, x[sel].max(), 20); ax.plot(xf, k * xf + b0, color=c, lw=1.2, ls="--" if mfc == "white" else "-")
        ax.plot([0], [b0], marker="*", ms=14, color=(c if mfc != "white" else "white"), mec=c, mew=1.3, zorder=5)
        print(lb, "intercept %.2e" % b0)
    for L in (12, 16, 20, 24):
        ax.axvline((12 / L) ** 2, color=GRID, lw=1, zorder=0); ax.text((12 / L) ** 2, -0.00072, f"L={L}", rotation=90, fontsize=7.5, color=TXT2, ha="right", va="bottom")
    ax.axhline(0, color=TXT2, lw=0.6)
    ax.set_xlabel("$(12/L)^2$   (lineare Fits nur mit L = 12–24, Stern = Achsenabschnitt)"); ax.set_ylabel(r"$\bar P_d$")
    ax.set_ylim(-0.0008, 0.0042); ax.set_xlim(-0.04, 1.12)
    ax.grid(axis="y", color=GRID, lw=0.5); ax.legend(frameon=False, fontsize=8, loc="upper left")
    ax.set_title("(b) Extrapolation mit L = 12–24: Bias ±4·10⁻⁴ (ein Drittel des Signals)", fontsize=9.5, loc="left", color=TXT)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "pd_limes.png")); plt.close(fig)
    print("written", OUT)
