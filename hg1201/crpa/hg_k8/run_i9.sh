#!/bin/bash
ROOT="$(cd "$(dirname "$0")/../../.." && pwd)"   # project root (from the script location)
# wartet auf den La2CuO4-Test, dann Hg1201 cRPA auf dem i9 (20 MPI)
until [ -f ../lco_test/done ]; do sleep 60; done
source ~/anaconda3/etc/profile.d/conda.sh; conda activate crpa
R=$ROOT/hg1201/crpa/respack/bin
export OMP_STACKSIZE=64M OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
set -ex
cp input_i9.in input.in
date
mpirun -np 20 $R/calc_chiqw < input.in > LOG.chiqw 2> chiqw.err
date
OMP_NUM_THREADS=16 $R/calc_w3d < input.in > LOG.W3d
OMP_NUM_THREADS=16 $R/calc_j3d < input.in > LOG.J3d
date
touch done
