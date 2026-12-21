#!/bin/bash
ROOT="$(cd "$(dirname "$0")/.." && pwd)"   # project root (from the script location)
# Stage 2b: L=16 near T_c at U=-4, n=0.5, to decide between the rho_s estimators
# (q=0 twist vs transverse q_min; at L<=12 they give T_c ~0.135 vs ~0.120).
# 3 betas x 8 independent replicas (sID 1..8, random seeds) = 24 single-threaded runs.
# Initial mu from the L=12 runs (mu_final ~ -0.72 ... -0.77), tuned to n=0.5 by MuTuner.
cd $ROOT
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 JULIA_NUM_THREADS=1
mkdir -p data/stage2b
declare -A MU0=( [8.0]=-0.770 [7.4]=-0.761 [6.9]=-0.720 )
NTHERM=${NTHERM:-2000}; NMEAS=${NMEAS:-6000}; NBINS=${NBINS:-20}
echo "start $(date)  NTHERM=$NTHERM NMEAS=$NMEAS NBINS=$NBINS"
for b in 8.0 7.4 6.9; do
  for s in 1 2 3 4 5 6 7 8; do
    julia --project=code/jl code/jl/run_ahm.jl -4.0 ${MU0[$b]} 16 16 $b 0.05 $NTHERM $NMEAS $NBINS $s data/stage2b 0.5 \
      > data/stage2b/log_L16_b${b}_s${s}.txt 2>&1 &
  done
done
wait
echo ALLDONE $(date)
