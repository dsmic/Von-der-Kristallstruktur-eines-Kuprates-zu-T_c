#!/bin/bash
ROOT="$(cd "$(dirname "$0")/.." && pwd)"   # project root (from the script location)
# Stage 1: SmoQy on 4x2, U=-4, mu=-0.5, vs ED (code/ed_ahm.py)
cd $ROOT
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 JULIA_NUM_THREADS=1
for b in 1.0 2.0 4.0; do
  for dt in 0.1 0.05; do
    julia --project=code/jl code/jl/run_ahm.jl -4.0 -0.5 4 2 $b $dt 2000 40000 40 1 data/stage1 \
      > data/stage1/log_b${b}_dt${dt}.txt 2>&1 &
  done
done
wait
echo ALLDONE
