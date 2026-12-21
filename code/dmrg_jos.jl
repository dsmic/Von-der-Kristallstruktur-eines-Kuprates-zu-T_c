# Josephson-type phase stiffness on a width-Ly cylinder (open along x, periodic or antiperiodic around y), ITensors DMRG.
# H = t-t'-t'' Hubbard - mu N - h sum_{edge bonds b} s_b (e^{i theta_e} Delta+_b + h.c.),  theta_e = 0 (left edge, x=0) and
# theta (right edge, x=Lx-1); d-wave signs s_b = +1 (x bonds), -1 (y bonds); Delta+_b singlet on bond b.
# Particle number is NOT conserved (pairing fields): only Sz and fermion parity; mu sets the density (grand canonical).
# E(theta) - E(0) ~ rho_x Ly theta^2 / (2 Lx) for a phase-stiff (paired) state, exponentially small for an insulator.
# Measures per column: density and the y-bond pair amplitude <Delta_y(x)> (modulus and phase -> phase winding).
# Also: Hellmann-Feynman dE/dtheta = <dH/dtheta> (right-edge terms), electron current I_e through every cut between
# columns c|c+1 (all t, t', t'' bonds crossing it), saved MPS (tag.jls). Bulk stiffness without contact term:
# rho = (dE/dtheta) / (Ly q), q = d arg Delta / dx in the interior; expected I_e = 2 dE/dtheta (pair charge 2).
# Usage: julia -t 4 code/dmrg_jos.jl Lx Ly U tp tpp mu h theta_over_pi tag [apbc 0/1] [chis] [sweeps] [N0 for the start state]
using ITensors, ITensorMPS, LinearAlgebra, Printf, Random, Serialization
Random.seed!(1234)   # same random start state for all theta (differences E(theta) - E(0) less sensitive to the start)

Lx, Ly = parse.(Int, ARGS[1:2]); U, tp, tpp, mu, h = parse.(Float64, ARGS[3:7]); theta = parse(Float64, ARGS[8]) * pi
tag = ARGS[9]; apbc = length(ARGS) >= 10 ? ARGS[10] == "1" : false
chis = length(ARGS) >= 11 ? parse.(Int, split(ARGS[11], ",")) : [200, 400, 800, 1200]
nsw = length(ARGS) >= 12 ? parse(Int, ARGS[12]) : 4
N = Lx * Ly; N0 = length(ARGS) >= 13 ? parse(Int, ARGS[13]) : 2 * round(Int, 0.4375 * N)
idx(x, y) = x * Ly + mod(y, Ly) + 1
seam(y, dy) = (apbc && (y + dy >= Ly || y + dy < 0)) ? -1.0 : 1.0     # antiperiodic around the cylinder: sign on the seam

let
    BLAS.set_num_threads(1)
    ITensors.NDTensors.Strided.disable_threads(); ITensors.enable_threaded_blocksparse(true)
    init = get(ENV, "JOS_INIT", "")             # optional start MPS (tag.jls of an earlier run, same Lx Ly), e.g. other h
    psi0 = init == "" ? nothing : deserialize(init)
    sites = psi0 === nothing ? siteinds("Electron", N; conserve_sz=true, conserve_nfparity=true) : siteinds(psi0)
    os = OpSum()
    bonds = Tuple{Int,Int,Int,Int,Float64}[]     # (x_i, i, x_j, j, signed t)
    for x in 0:Lx-1, y in 0:Ly-1
        for (dx, dy, t) in ((1, 0, 1.0), (0, 1, 1.0), (1, 1, tp), (1, -1, tp), (2, 0, tpp), (0, 2, tpp))
            (t == 0 || x + dx > Lx - 1) && continue
            push!(bonds, (x, idx(x, y), x + dx, idx(x + dx, y + dy), t * seam(y, dy)))
        end
    end
    for (xi, i, xj, j, tt) in bonds, s in ("up", "dn")
        os += -tt, "Cdag$s", i, "C$s", j
        os += -tt, "Cdag$s", j, "C$s", i
    end
    for i in 1:N
        os += U, "Nupdn", i
        os += -mu, "Ntot", i
    end
    # edge bonds: y bonds inside the edge column and the x bond into the bulk; amplitude of Delta+_{ij} carries the seam sign
    function edgebonds(x, inward)
        bs = Tuple{Int,Int,Float64}[]
        for y in 0:Ly-1
            Ly > 2 || y == 0 || continue
            push!(bs, (idx(x, y), idx(x, y + 1), -1.0 * seam(y, 1)))
            push!(bs, (idx(x, y), idx(x + inward, y), 1.0))
        end
        return bs
    end
    function addpair!(o, a, i, j)                # a Delta+_{ij} + h.c.,  Delta+ = (c+_iu c+_jd - c+_id c+_ju)/sqrt2 (1/sqrt2 in a)
        o += a, "Cdagup", i, "Cdagdn", j
        o += -a, "Cdagdn", i, "Cdagup", j
        o += conj(a), "Cdn", j, "Cup", i         # h.c.: (c_jd c_iu - c_ju c_id) conj(a)
        o += -conj(a), "Cup", j, "Cdn", i
        return o
    end
    for (x, inward, th) in ((0, 1, 0.0), (Lx - 1, -1, theta)), (i, j, s) in edgebonds(x, inward)
        os = addpair!(os, -h * s * exp(im * th) / sqrt(2), i, j)
    end
    dH = OpSum()                                 # dH/dtheta: right edge, a -> i a
    for (i, j, s) in edgebonds(Lx - 1, -1)
        dH = addpair!(dH, im * (-h * s * exp(im * theta) / sqrt(2)), i, j)
    end
    H = MPO(os, sites)
    nh = N - N0; holes = nh > 0 ? Set(round.(Int, range(1, N, length=nh))) : Set{Int}()
    st = String[]; k = 0
    for i in 1:N
        i in holes ? push!(st, "Emp") : (push!(st, iseven(k) ? "Up" : "Dn"); k += 1)
    end
    psi = psi0 === nothing ? random_mps(ComplexF64, sites, st; linkdims=10) : psi0
    psi0 === nothing || println("start MPS from $init, maxlinkdim ", maxlinkdim(psi))
    t0 = time(); E = 0.0
    for chi in chis
        sw = Sweeps(nsw); setmaxdim!(sw, chi); setcutoff!(sw, 1e-10); setnoise!(sw, chi == chis[end] ? 0.0 : 1e-5)
        E, psi = dmrg(H, psi, sw; outputlevel=0)
        @printf("chi %d: E = %.8f  <N> = %.4f  maxlinkdim %d  (%.0fs)\n", chi, real(E), sum(expect(psi, "Ntot")), maxlinkdim(psi), time() - t0)
        flush(stdout)
    end
    n = expect(psi, "Ntot")
    dens = [sum(n[x*Ly+1:(x+1)*Ly]) / Ly for x in 0:Lx-1]
    pair = ComplexF64[]
    for x in 0:Lx-1    # <Delta_y(x)>: mean over the y bonds (x,y)-(x,y+1) of the column, seam bond times its sign
        o = OpSum()
        for y in 0:(Ly > 2 ? Ly - 1 : 0)
            i, j = idx(x, y), idx(x, y + 1); w = seam(y, 1) / sqrt(2) / (Ly > 2 ? Ly : 1)
            o += w, "Cdn", j, "Cup", i
            o += -w, "Cup", j, "Cdn", i
        end
        push!(pair, inner(psi', MPO(o, sites), psi))
    end
    dEdth = real(inner(psi', MPO(dH, sites), psi))
    cur = Float64[]
    for c in 0:Lx-2    # electron current left -> right through the cut c|c+1: i t (c+_j c_i - c+_i c_j), i left, j right
        o = OpSum()
        for (xi, i, xj, j, tt) in bonds, s in ("up", "dn")
            xi <= c < xj || continue
            o += im * tt, "Cdag$s", j, "C$s", i
            o += -im * tt, "Cdag$s", i, "C$s", j
        end
        push!(cur, real(inner(psi', MPO(o, sites), psi)))
    end
    serialize(tag * ".jls", psi)
    open(tag * ".txt", "w") do f
        println(f, "# Lx $Lx Ly $Ly U $U tp $tp tpp $tpp mu $mu h $h theta/pi $(theta / pi) apbc $apbc chimax $(maxlinkdim(psi))")
        println(f, "E = ", real(E), "  N = ", sum(n))
        println(f, "density per column: ", round.(dens, digits=5))
        println(f, "|Delta_y(x)|: ", round.(abs.(pair), digits=5))
        println(f, "arg Delta_y(x)/pi: ", round.(angle.(pair) ./ pi, digits=4))
        println(f, "dE/dtheta (HF) = ", dEdth)
        println(f, "I_e per cut c|c+1: ", round.(cur, digits=6))
    end
    println("dE/dtheta (HF) = ", dEdth)
    println("I_e per cut c|c+1: ", round.(cur, digits=5))
    println("density per column: ", round.(dens, digits=4))
    println("|Delta_y(x)|: ", round.(abs.(pair), digits=4))
    println("arg Delta_y(x)/pi: ", round.(angle.(pair) ./ pi, digits=3))
end
