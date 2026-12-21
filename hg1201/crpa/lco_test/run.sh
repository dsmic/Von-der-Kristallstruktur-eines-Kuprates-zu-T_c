#!/bin/bash
ROOT="$(cd "$(dirname "$0")/../../.." && pwd)"   # project root (from the script location)
source ~/anaconda3/etc/profile.d/conda.sh; conda activate crpa
R=$ROOT/hg1201/crpa/respack/bin
export OMP_STACKSIZE=64M
set -ex
date
OMP_NUM_THREADS=16 pw.x -inp La2CuO4.scf.in > scf.out
date
python $R/qe2respack.py tmp/scf/La2CuO4.save > q2r.log 2>&1
export OMP_NUM_THREADS=16
$R/calc_wannier < input.in > LOG.wannier
date
mpirun -np 1 $R/calc_chiqw < input.in > LOG.chiqw
date
$R/calc_w3d < input.in > LOG.W3d
$R/calc_j3d < input.in > LOG.J3d
date
touch done
