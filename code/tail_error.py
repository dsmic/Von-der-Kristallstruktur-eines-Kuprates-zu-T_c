"""Error bars that stay valid for heavy-tailed measurements (Wan and Zhang, arXiv:2507.08937, sec. II B), for the single values of --rho_a --rho_fac / --rho_fac2 --dump runs (<tag>_smp.npz).
Stiffness with one response factor, linearised at the best factor g (rho* is stationary in g): y = w (D + 2 g (X - D) + g^2 h2 - 4N rho) / <w>, x and y direction of a sample averaged, mean over the rounds
of every chain (independent bins). Three numbers: usual standard error; intervals from the m-out-of-n bootstrap of the studentised mean (m = n^0.75, valid also for infinite variance; asymmetric);
Hill exponent alpha of the single values (alpha <= 2: infinite variance; >= 3 harmless). Usage: python tail_error.py a_smp.npz [...]"""
import sys, json
import numpy as np
MU = 1.7
def values(f):
    Z = np.load(f); sg = np.real(Z["sg"]); el = np.real(Z["el"]); W = sg.mean(); Y = []; ks = [k for k in Z.files if k.startswith("X_")]; m = Z[ks[0]].shape[-1]; col = []
    for k in ks:   # columns D, b = X - D, Y1, Y2, YN, N as real parts of w x value
        X = Z[k]; r = lambda t: np.real(Z["sg"] * t); q = (lambda i: X[..., 7 + i] + 2 * X[..., 10 + i] + X[..., 13 + i]) if m == 16 else (lambda i: X[..., 4 + i]) if m == 8 else (lambda i: X[..., 4 + i] if i < 2 else 0 * X[..., 0])
        N = X[..., 4] if m == 16 else X[..., 7] if m == 8 else 0 * X[..., 0]; col.append([r(X[..., 3]), r(X[..., 0] - X[..., 3]), r(q(0)), r(q(1)), r(q(2)), r(N)])
    D, b, Y1, Y2, YN, N = (sum(c[i] for c in col) / len(col) for i in range(6)); O = (sg * el).mean() / W - MU * N.mean() / W; h = Y1 - MU * YN - O * Y2; g = -b.mean() / h.mean()
    y = (D + 2 * g * b + g * g * h) / W; y0 = y.mean(); lin = y - y0 * sg / W - g * g * (Y2.mean() / W) * (sg * el - MU * N - O * sg) / W; return y0, g, lin, h / W   # with the fluctuations of <w> and of the energy
def boot(z, nb=20000, seed=0):   # z: independent bins with mean 0; studentised m-out-of-n bootstrap -> 68 % and 95 % intervals for the true mean relative to the estimate
    n = len(z); m = int(n ** .75); g = np.random.default_rng(seed); se = z.std(ddof=1) / np.sqrt(n); T = np.concatenate([(lambda s: (s.mean(1) - z.mean()) / (s.std(1, ddof=1) / np.sqrt(m)))(z[g.integers(0, n, (2000, m))]) for _ in range(nb // 2000)])
    q = np.quantile(T, [.025, .16, .84, .975]); return se, -q[::-1] * se
def hill(v, q): a = np.sort(np.abs(v - np.median(v)).ravel())[::-1]; k = max(10, int(len(a) * q)); return 1 / np.mean(np.log(a[:k] / a[k])), k
if __name__ == "__main__":
    for f in sys.argv[1:]:
        y0, g, lin, h = values(f); r = json.load(open(f.replace("_smp.npz", ".json"))); nf = 4. * r["Lx"] * r["Ly"]; c = lin.mean(1) / nf; se, i = boot(c); a, k = hill(h, .005); top = np.sort((h - h.mean()).ravel() ** 2)[::-1]
        print(f"{f.split('/')[-1]:26s} rho {y0 / nf:.4f} g {g:.2f}  error {se:.4f}  68 %: {i[1]:+.4f} {i[2]:+.4f}  95 %: {i[0]:+.4f} {i[3]:+.4f} (usual +-{1.96 * se:.4f})   alpha {a:.1f}({a / np.sqrt(k):.1f})  variance in the top 0.1 %: {top[:max(1, len(top) // 1000)].sum() / top.sum():.2f}")
