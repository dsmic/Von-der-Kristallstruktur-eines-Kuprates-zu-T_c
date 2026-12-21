# <Delta> on every y bond (x,y)-(x,y+1) and every x bond (x,y)-(x+1,y) of a saved dmrg_jos.jl MPS (APBC seam sign applied to the seam y bond)
# Usage: julia code/jos_bonds.jl tag.jls Lx Ly apbc(0/1)
using ITensors, ITensorMPS, Serialization, Printf
psi = deserialize(ARGS[1]); Lx, Ly = parse.(Int, ARGS[2:3]); apbc = ARGS[4] == "1"; s = siteinds(psi)
idx(x, y) = x * Ly + mod(y, Ly) + 1
function D(i, j, w)
    o = OpSum()
    o += w / sqrt(2), "Cdn", j, "Cup", i
    o += -w / sqrt(2), "Cup", j, "Cdn", i
    return inner(psi', MPO(o, s), psi)
end
for x in 0:Lx-1
    ys = [D(idx(x, y), idx(x, y + 1), (apbc && y == Ly - 1) ? -1.0 : 1.0) for y in 0:Ly-1]
    xs = x < Lx - 1 ? [D(idx(x, y), idx(x + 1, y), 1.0) for y in 0:Ly-1] : ComplexF64[]
    @printf("x=%2d  y-bonds: %s   x-bonds: %s\n", x, join([@sprintf("%+.3f%+.3fi", real(v), imag(v)) for v in ys], " "), join([@sprintf("%+.3f%+.3fi", real(v), imag(v)) for v in xs], " "))
end
