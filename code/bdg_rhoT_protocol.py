"""As bdg_rhoT_q.py, but exactly the VAFQMC protocol: real-space BdG state phi_MF with the trained alpha0, both spins at the same twist, pair winding
round(2 ts), pair field not modulated; finite-difference d<J>/dA for A cos(q r_perp) (m = 1) and uniform A (m = 0), 12x12, 10 twists, x and y."""
import numpy as np
L = 12; N = L*L
T = [(.222,.062),(.188,.111),(.25,.167),(.333,.125),(.344,.241),(.375,.056),(.389,.312),(.406,.352),(.438,.278),(.444,.031)]
def H(tw, tp, tpp, A, m, d):
    h = np.zeros((N,N), complex); j = np.zeros((N,N), complex); D = np.zeros((N,N), complex); q = 2*np.pi*m/L; t2 = 2*np.pi*np.array(tw)/L
    w = np.round(2*np.array(tw))
    for x in range(L):
        for y in range(L):
            a = x+L*y
            for dx, dy, t, s in ((1,0,-1,1),(0,1,-1,-1),(1,1,-tp,0),(1,-1,-tp,0),(2,0,-tpp,0),(0,2,-tpp,0)):
                b = (x+dx)%L+L*((y+dy)%L); r = (y+dy/2, x+dx/2)[d]; e = (dx,dy)[d]; c = np.cos(q*r)
                g = t*np.exp(1j*(t2[0]*dx+t2[1]*dy+A*e*c)); h[b,a] += g; h[a,b] += np.conj(g); dg = 1j*e*c*g; j[b,a] += dg; j[a,b] += np.conj(dg)   # orientation as vafqmc.hopping
                if s:
                    ph = s*np.exp(1j*np.pi*(w[0]*(2*x+dx)+w[1]*(2*y+dy))/L); D[a,b] += ph; D[b,a] += ph
    return h, j, D
stag = np.array([(-1)**(i%L+i//L) for i in range(N)])
def K(tw, a0, m, d, dl=1e-4):
    tp, tpp, af, mu, D0 = a0
    def J(A):
        h, j, D = H(tw, tp, tpp, A, m, d); D = D0*D
        e, v = np.linalg.eigh(np.block([[h+np.diag(af*stag-mu), D],[D.conj().T, -h.T+np.diag(af*stag+mu)]])); P = v[:,:N]@v[:,:N].conj().T
        return (np.trace(j@P[:N,:N]) - np.trace(j.T@P[N:,N:]).real).real/(N*(0.5 if m else 1.0))/4
    return (J(dl)-J(-dl))/(2*dl)
def run(name, a0):
    r = np.array([[(K(t,a0,1,d), K(t,a0,0,d)) for d in (0,1)] for t in T]); se = lambda v: v.std(ddof=1)/len(v)**.5
    q = r[:,:,0].mean(1); u = r[:,:,1].mean(1)
    print(f"{name:34s} rho_T {q.mean():+.4f}({se(q):.4f})  rho_a {u.mean():+.4f}({se(u):.4f})  ratio {q.mean()/u.mean():+.3f}   positive at {np.sum(q>0)}/10 twists")
if __name__ == "__main__":
    x = [-.186,.026,.151,-.724,.059]
    run("trained BCS state (xb)", x); run("same, D0 = 0.03", x[:4]+[.03]); run("same, D0 = 0.12", x[:4]+[.12]); run("same, AF = 0", x[:2]+[0.]+x[3:]); run("same, D0 = 0 (normal)", x[:4]+[1e-7])
    print("measured VAFQMC: paired 0.0146(18) / 0.0603(9) = 0.24(3); unpaired -0.0032(8) / 0.0667 = -0.05")
