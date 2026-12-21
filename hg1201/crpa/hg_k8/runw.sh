#!/bin/bash
ROOT="$(cd "$(dirname "$0")/../../.." && pwd)"   # project root (from the script location)
source ~/anaconda3/etc/profile.d/conda.sh; conda activate crpa
R=$ROOT/hg1201/crpa/respack/bin
export OMP_STACKSIZE=64M OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
set -ex
python $R/qe2respack.py tmp/hg1201.save > q2r.log 2>&1
$R/calc_wannier < input.in > LOG.wannier
touch wdone
