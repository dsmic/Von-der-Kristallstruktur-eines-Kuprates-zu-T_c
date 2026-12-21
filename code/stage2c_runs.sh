#!/bin/bash
ROOT="$(cd "$(dirname "$0")/.." && pwd)"   # project root (from the script location)
# Stage 2c: L=16 at lower T (beta 8.7 and 10.0 = same grid as the L<=12 runs of stage 2), U=-4, n=0.5.
# Purpose: q_min crossing at L=16 (lies below T=0.125) and rho_s(L) at fixed T for a Weber-Minnhagen analysis.
# 2 betas x 8 replicas = 16 single-threaded runs; output into data/stage2b so code/stage2b_ana.py combines them.
# mu0 from the L=12 runs at beta 8.7/10 (mu_final ~ -0.763); run_ahm.jl now uses update_stabilization_frequency=true.
cd $ROOT
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 JULIA_NUM_THREADS=1
declare -A MU0=( [8.7]=-0.763 [10.0]=-0.763 )
NTHERM=${NTHERM:-2000}; NMEAS=${NMEAS:-6000}; NBINS=${NBINS:-20}
echo "start $(date)  NTHERM=$NTHERM NMEAS=$NMEAS NBINS=$NBINS"
for b in 8.7 10.0; do
  for s in 1 2 3 4 5 6 7 8; do
    julia --project=code/jl code/jl/run_ahm.jl -4.0 ${MU0[$b]} 16 16 $b 0.05 $NTHERM $NMEAS $NBINS $s data/stage2b 0.5 \
      > data/stage2b/log_L16_b${b}_s${s}.txt 2>&1 &
  done
done
wait
echo ALLDONE $(date)
