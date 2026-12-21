#!/bin/bash
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"   # project root (from the script location)
source ~/anaconda3/etc/profile.d/conda.sh; conda activate crpa
R=$ROOT/hg1201/crpa/respack/bin
export OMP_STACKSIZE=64M OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=1
for w in 0.6 1.5; do (cd wtest_$w && $R/calc_wannier < input.in > LOG.wannier 2>&1; grep "I_STEP SPREAD" LOG.wannier | tail -1) & done; wait
