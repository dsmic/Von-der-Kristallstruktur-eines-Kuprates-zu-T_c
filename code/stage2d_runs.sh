#!/bin/bash
ROOT="$(cd "$(dirname "$0")/.." && pwd)"   # project root (from the script location)
# Stage 2d: L=8 towards T -> 0 (beta 12.5, 15, 20, 25), U=-4, n=0.5.
# Purpose: ground-state reference rho_s(L=8) for the NQS comparison of phase C (8x8), and rho_s(T->0).
# 4 betas x 4 replicas = 16 single-threaded runs, 15000 measurements each (4 x 15000 = 60000 as in stage 2 L=8).
cd $ROOT
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 JULIA_NUM_THREADS=1
NTHERM=${NTHERM:-2000}; NMEAS=${NMEAS:-15000}; NBINS=${NBINS:-50}
echo "start $(date)  NTHERM=$NTHERM NMEAS=$NMEAS NBINS=$NBINS"
for b in 25.0 20.0 15.0 12.5; do
  for s in 1 2 3 4; do
    julia --project=code/jl code/jl/run_ahm.jl -4.0 -0.763 8 8 $b 0.05 $NTHERM $NMEAS $NBINS $s data/stage2d 0.5 \
      > data/stage2d/log_L8_b${b}_s${s}.txt 2>&1 &
  done
done
wait
echo ALLDONE $(date)
