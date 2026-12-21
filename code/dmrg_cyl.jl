# DMRG (ITensors/ITensorMPS) for the t-t'-t'' Hubbard model on a width-Ly cylinder (open along x, periodic around y).
# Same model and observables as code/dmrg_cyl.py (TeNPy); (0,2) bonds on Ly=4 are added from both ends -> 2 t''_y,
# like nqs_sbp.py with PBC; --tppy sets t''_y separately. Site order: column-major (y fastest), no snake.
# Usage: julia -t 8 code/dmrg_cyl.jl Lx Ly Nup Ndn U tag [tp] [tpp] [tppy] [chi list e.g. 250,500,1000] [sweeps per chi]
#        [chis at which to measure, e.g. 3000,4000,6000; default: last chi only]
using ITensors, ITensorMPS, LinearAlgebra, Printf, Serialization

Lx, Ly, Nup, Ndn = parse.(Int, ARGS[1:4]); U = parse(Float64, ARGS[5]); tag = ARGS[6]
tp = length(ARGS) >= 7 ? parse(Float64, ARGS[7]) : 0.0
tpp = length(ARGS) >= 8 ? parse(Float64, ARGS[8]) : 0.0
tppy = length(ARGS) >= 9 ? parse(Float64, ARGS[9]) : tpp
chis = length(ARGS) >= 10 ? parse.(Int, split(ARGS[10], ",")) : [250, 500, 1000, 2000]
nsw = length(ARGS) >= 11 ? parse(Int, ARGS[11]) : 4
meas = length(ARGS) >= 12 ? parse.(Int, split(ARGS[12], ",")) : [chis[end]]
N = Lx * Ly
idx(x, y) = x * Ly + mod(y, Ly) + 1          # x in 0:Lx-1 (open), y periodic

let
    BLAS.set_num_threads(1)   # block-sparse threading over QN blocks instead
    ITensors.NDTensors.Strided.disable_threads(); ITensors.enable_threaded_blocksparse(true)   # this order avoids the warning
    sites = siteinds("Electron", N; conserve_qns=true)
    os = OpSum()
    for x in 0:Lx-1, y in 0:Ly-1
        for (dx, dy, t) in ((1, 0, 1.0), (0, 1, 1.0), (1, 1, tp), (1, -1, tp), (2, 0, tpp), (0, 2, tppy))
            (t == 0 || x + dx > Lx - 1) && continue
            i, j = idx(x, y), idx(x + dx, y + dy)
            for s in ("up", "dn")
                os += -t, "Cdag$s", i, "C$s", j
                os += -t, "Cdag$s", j, "C$s", i
            end
        end
    end
    for i in 1:N
        os += U, "Nupdn", i
    end
    H = MPO(os, sites)
    nh = N - Nup - Ndn
    holes = nh > 0 ? Set(round.(Int, range(1, N, length=nh))) : Set{Int}()
    st = String[]; cu = 0; cd = 0
    for i in 1:N
        if i in holes
            push!(st, "Emp")
        elseif (cu <= cd && cu < Nup) || cd >= Ndn
            push!(st, "Up"); cu += 1
        else
            push!(st, "Dn"); cd += 1
        end
    end
    @assert cu == Nup && cd == Ndn
    function measure(psi, E)
        # singlet pair correlations <Delta+_a(x0) Delta_b(x0+r)>, a,b in {y, x} bonds at y0 = 0
        function pc(psi, i, j, k, l)
            o = OpSum()
            for (s1, a1, a2) in ((1, "up", "dn"), (-1, "dn", "up")), (s2, b1, b2) in ((1, "dn", "up"), (-1, "up", "dn"))
                # Delta+_{ij} = (c+_i,up c+_j,dn - c+_i,dn c+_j,up)/sqrt2 ; Delta_{kl} = (c_l,dn c_k,up - c_l,up c_k,dn)/sqrt2
                o += 0.5 * s1 * s2, "Cdag$a1", i, "Cdag$a2", j, "C$b1", l, "C$b2", k
            end
            return real(inner(psi', MPO(o, sites), psi))
        end
        open(tag * ".txt", "a") do f
            println(f, "# chi ", maxlinkdim(psi), "  E = ", E)
            for r in 1:min(Lx ÷ 2, Lx - 2 - x0)
                yy = pc(psi, idx(x0, 0), idx(x0, 1), idx(x0 + r, 0), idx(x0 + r, 1))
                xx = pc(psi, idx(x0, 0), idx(x0 + 1, 0), idx(x0 + r, 0), idx(x0 + r + 1, 0))
                yx = pc(psi, idx(x0, 0), idx(x0, 1), idx(x0 + r, 0), idx(x0 + r + 1, 0))
                line = @sprintf("r=%d: P_yy %+.4e  P_xx %+.4e  P_yx %+.4e", r, yy, xx, yx)
                println(line); println(f, line); flush(stdout)
            end
            n = expect(psi, "Ntot")
            println(f, "density per column: ", round.([sum(n[x*Ly+1:(x+1)*Ly]) / Ly for x in 0:Lx-1], digits=4))
        end
    end
    x0 = Lx ÷ 4
    psi = random_mps(sites, st; linkdims=10)
    t0 = time()
    for chi in chis
        sw = Sweeps(nsw); setmaxdim!(sw, chi); setcutoff!(sw, 1e-10); setnoise!(sw, chi == chis[end] ? 0.0 : (chi <= 500 ? 1e-4 : 1e-5))
        E, psi = dmrg(H, psi, sw; outputlevel=0)
        @printf("chi %d: E = %.8f  E/site = %.6f  maxlinkdim %d  (%.0fs)\n", chi, E, E / N, maxlinkdim(psi), time() - t0)
        flush(stdout)
        if chi in meas
            measure(psi, E); @printf("  measured (%.0fs)\n", time() - t0); flush(stdout)
            serialize(tag * ".jls", psi)   # overwritten at each measured chi (restart / later observables)
        end
    end
end
