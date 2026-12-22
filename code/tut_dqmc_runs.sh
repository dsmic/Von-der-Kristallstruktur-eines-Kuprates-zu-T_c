#!/bin/bash
ROOT="$(cd "$(dirname "$0")/.." && pwd)"   # project root (from the script location)
# Example of notes/tutorial_dqmc.md: 4x2, U -4, mu -0.5, beta 2 and 4, dtau 0.1 and 0.05 (4 runs, ~1 min each)
cd $ROOT; mkdir -p data/tut_dqmc
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 JULIA_NUM_THREADS=1
for b in 2.0 4.0; do for dt in 0.1 0.05; do
  julia --project=code/jl code/jl/run_ahm.jl -4.0 -0.5 4 2 $b $dt 2000 20000 40 1 data/tut_dqmc > data/tut_dqmc/log_b${b}_dt${dt}.txt 2>&1 &
done; done
wait
