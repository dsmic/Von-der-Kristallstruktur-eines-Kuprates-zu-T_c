#!/bin/bash
export PATH=/workspace/crpa/bin:$PATH
R=/workspace/respack/bin
export OMP_STACKSIZE=64M OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
set -ex
cp input_inst.in input.in
date
mpirun --allow-run-as-root -np 18 $R/calc_chiqw < input.in > LOG.chiqw 2> chiqw.err
date
OMP_NUM_THREADS=16 $R/calc_w3d < input.in > LOG.W3d
OMP_NUM_THREADS=16 $R/calc_j3d < input.in > LOG.J3d
date
touch done
