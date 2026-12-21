#!/bin/bash
ROOT="$(cd "$(dirname "$0")/.." && pwd)"   # project root (from the script location)
# Stage 2: reproduce Paiva 2004 / Fontenele 2022 T_c at U=-4, n=0.5 (literature: 0.133(2), 0.14(2))
# 3 sizes x 8 temperatures = 24 single-threaded runs, Delta tau = 0.05, mu tuned to n=0.5.
cd $ROOT
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 JULIA_NUM_THREADS=1
BETAS="10.0 8.7 8.0 7.4 6.9 6.25 5.55 4.75"
declare -A NMEAS=( [12]=20000 [10]=40000 [8]=60000 )
for L in 12 10 8; do
  for b in $BETAS; do
    julia --project=code/jl code/jl/run_ahm.jl -4.0 -0.75 $L $L $b 0.05 2000 ${NMEAS[$L]} 50 1 data/stage2 0.5 \
      > data/stage2/log_L${L}_b${b}.txt 2>&1 &
  done
done
wait
echo ALLDONE $(date)
