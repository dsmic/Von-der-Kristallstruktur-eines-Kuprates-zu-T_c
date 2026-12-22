#!/bin/bash
# Whole chain structure -> t, t', t'' for Hg1201 from the versioned inputs (notes/tutorial_struktur.md). ~17 min with 6 MPI processes (i9).
# Usage: bash hg1201/run_chain.sh WORKDIR [NPROC=6]     needs: conda env dft (code/environment_dft.yml), pseudopotentials in hg1201/pseudo/:
#   PseudoDojo NC SR (ONCVPSP v0.4), PBE, standard, UPF (www.pseudo-dojo.org), renamed to Hg.upf Ba.upf Cu.upf O.upf
HERE="$(cd "$(dirname "$0")" && pwd)"; W=${1:?workdir}; NP=${2:-6}
B=${DFTBIN:-$HOME/anaconda3/envs/dft/bin}; export OMP_NUM_THREADS=1 OMPI_MCA_btl=self,sm   # one node: shared memory only (no TCP warnings)
( cd "$HERE/pseudo" && md5sum -c - <<SUM
c897849fa28beee15c5add2cfc35ddc0  Hg.upf
d1993ebf099ea5c29fdb9ecc5bd2bc91  Ba.upf
5fe87f3b4a9befbfed2d60ad3362dad9  Cu.upf
3e3f909f7470e8921608ab6b1f57bbae  O.upf
SUM
) || { echo "pseudopotentials missing or different"; exit 1; }
set -e; mkdir -p "$W"; cd "$W"; ln -sfn "$HERE/pseudo" pseudo
cp "$HERE"/{scf,bands,bandsx}.in "$HERE"/w1/{nscf,pw2wan}.in "$HERE/hr_params.py" .
cp "$HERE/scan_B/hg1201.win" .                                   # window B: outer [-3, 3] eV, frozen [-0.45, 0.10] eV around E_F
step() { local t0=$SECONDS; echo "$1 ..."; shift; "$@"; echo "    $((SECONDS - t0)) s"; }
P="$B/mpirun -np $NP"
step "1 SCF (charge density)"          sh -c "$P $B/pw.x -in scf.in > scf.out"
grep "the Fermi energy" scf.out
step "2 bands along G-X-M-G-Z"         sh -c "$P $B/pw.x -in bands.in > bands.out && $B/bands.x -in bandsx.in > bandsx.out"
step "3 all k points for Wannier90"    sh -c "$P $B/pw.x -in nscf.in > nscf.out"
$B/wannier90.x -pp hg1201
step "4 overlaps and projections"      sh -c "$B/pw2wannier90.x -in pw2wan.in > pw2wan.out"
step "5 Wannier function"              $B/wannier90.x hg1201
grep "Omega Total" hg1201.wout | tail -n 1
$B/python hr_params.py hg1201_hr.dat "chain"
