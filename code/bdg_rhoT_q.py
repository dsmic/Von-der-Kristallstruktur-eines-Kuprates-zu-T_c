"""Mean-field check: which fraction of the stiffness does the static transverse response rho_T(q) of a fully superfluid BCS state (T = 0) show?
K_T(q) = K_dia - Lambda_T(q), K_dia = (2/N) sum v_k^2 d2eps/dkx2, Lambda_T = (2/N) sum_k vx(k+q/2)^2 (u v' - v u')^2/(E + E'), q along y.
q -> 0: K_T = K_dia (everything superfluid); normal state: K_T(q -> 0) ~ 0. Delta_k = 2 D0 (cos kx - cos ky), hopping 1 (as phi_MF, alpha0).
Clean mean-field state without vertex corrections; only the ratio K_T(q)/K_dia is meant to be used."""
import sys, numpy as np
def kt(L, ts, tp, mu, D0, m):
    kx = 2*np.pi*(np.arange(L)+ts[0])/L; ky = 2*np.pi*(np.arange(L)+ts[1])/L; X, Y = np.meshgrid(kx, ky); q = 2*np.pi*m/L
    eps = lambda x, y: -2*(np.cos(x)+np.cos(y)) - 4*tp*np.cos(x)*np.cos(y) - mu
    gap = lambda x, y: 2*D0*(np.cos(x)-np.cos(y))
    e, d, e1, d1 = eps(X, Y), gap(X, Y), eps(X, Y+q), gap(X, Y+q); E, E1 = np.hypot(e, d), np.hypot(e1, d1)
    v2 = 0.5*(1-e/E); n = 2*v2.mean()
    dia = 2*np.mean(v2*(2*np.cos(X)+4*tp*np.cos(X)*np.cos(Y)))
    vx = 2*np.sin(X)+4*tp*np.sin(X)*np.cos(Y+q/2)
    return dia, dia - 2*np.mean(vx**2*0.5*(1-(e*e1+d*d1)/(E*E1))/(E+E1)), n, np.mean(d/(2*E)*(np.cos(X)-np.cos(Y)))/2
def mu_for(n0, L, ts, tp, D0):
    a, b = -4., 3.
    for _ in range(60):
        c = (a+b)/2
        if kt(L, ts, tp, c, D0, 1)[2] < n0: a = c
        else: b = c
    return c
if __name__ == "__main__":
    tp, n0 = float(sys.argv[1]), 0.875
    print(f"tp0 = {tp}; columns: K_T(q)/K_dia for q = 2pi/12, 2pi/24, 2pi/48, 2pi/96 (bulk, L = 960, generic twist); F = nn pair amplitude")
    for D0 in (1e-5, 0.024, 0.04, 0.059, 0.08, 0.12, 0.2, 0.4):
        L = 960; ts = (.3, .2); mu = mu_for(n0, L, ts, tp, D0)
        r = [kt(L, ts, tp, mu, D0, L//l) for l in (12, 24, 48, 96)]
        print(f"D0 {D0:.3f} mu {mu:+.3f} F {r[0][3]:.4f}  " + "  ".join(f"{a[1]/a[0]:.3f}" for a in r))
    T = [(.222,.062),(.188,.111),(.25,.167),(.333,.125),(.344,.241),(.375,.056),(.389,.312),(.406,.352),(.438,.278),(.444,.031)]
    for D0 in (1e-5, 0.024, 0.059):
        R = []
        for t in T:
            for s in (t, t[::-1]):
                mu = mu_for(n0, 12, s, tp, D0); a = kt(12, s, tp, mu, D0, 1); R.append(a[1]/a[0])
        print(f"12x12, 10 twists, x and y, q = 2pi/12: D0 {D0:.3f}  K_T/K_dia = {np.mean(R):.3f} +- {np.std(R)/len(R)**.5:.3f}")
