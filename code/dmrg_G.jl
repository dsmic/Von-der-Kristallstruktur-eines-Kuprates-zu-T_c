# Equal-time correlations along one leg of a saved dmrg_cyl.jl MPS (tag.jls): single-particle G(r) = sum_s <c+_{x0,0,s} c_{x0+r,0,s}>,
# spin <Sz Sz>, density <n n> - <n><n>. Insulator: G and pair correlations exponential; Luther-Emery (paired): G exp, pairs power law;
# metal: G power law. Usage: julia -t 8 code/dmrg_G.jl tag.jls Lx Ly x0 x1 out.txt
using ITensors, ITensorMPS, Serialization, Printf
fn = ARGS[1]; Lx, Ly, x0, x1 = parse.(Int, ARGS[2:5]); out = ARGS[6]
idx(x, y) = x * Ly + mod(y, Ly) + 1
psi = deserialize(fn); println("loaded, maxlinkdim ", maxlinkdim(psi)); flush(stdout)
rng = idx(x0, 0):idx(x1, 0); leg = [idx(x, 0) - first(rng) + 1 for x in x0:x1]
t0 = time()
Gu = correlation_matrix(psi, "Cdagup", "Cup"; sites=rng); println("G_up done ", round(time() - t0)); flush(stdout)
Gd = correlation_matrix(psi, "Cdagdn", "Cdn"; sites=rng)
SS = correlation_matrix(psi, "Sz", "Sz"; sites=rng); println("SzSz done ", round(time() - t0)); flush(stdout)
NN = correlation_matrix(psi, "Ntot", "Ntot"; sites=rng); n = expect(psi, "Ntot"; sites=rng)
open(out, "w") do f
    println(f, "# $fn  leg y=0, x0=$x0, columns x0+r;  r  G(r)  SzSz(r)  nn_conn(r)")
    for r in 1:(x1 - x0)
        a, b = leg[1], leg[1 + r]
        G = real(Gu[a, b] + Gd[a, b]); s = real(SS[a, b]); c = real(NN[a, b]) - n[a] * n[b]
        @printf(f, "%d  %+.6e  %+.6e  %+.6e\n", r, G, s, c)
    end
end
println("written ", out, "  ", round(time() - t0), " s")
