#!/bin/bash
ROOT="$(cd "$(dirname "$0")/.." && pwd)"   # project root (from the script location)
# Job queue (2026-11-22), runs alongside stage 2d and fills free cores (max MAXJ julia runs at once).
# Priority 1: 4x8 (Lx=8, Ly=4) at n=0.5, T -> 0 reference for the NQS ladder 4x4 -> 4x8 -> 8x8.
# Priority 2: n=7/8, U=-4: (a) T_KT scan L=16 (long jobs first), L=12, L=8;
#                          (b) T -> 0 references 4x4, 8x4, 8x8.
# x and y current correlators are both measured (pairs (1,1),(2,2)); reader must be extended for yy.
cd $ROOT
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 JULIA_NUM_THREADS=1
MAXJ=${MAXJ:-22}
echo "start $(date) MAXJ=$MAXJ"
job() { # n mu0 Lx Ly beta nmeas nbins sid outdir
  while [ "$(pgrep -c -f 'run_ahm.jl')" -ge "$MAXJ" ]; do sleep 120; done
  echo "launch $(date +%a_%H:%M) n=$1 L=$3x$4 b=$5 meas=$6 s=$8"
  julia --project=code/jl code/jl/run_ahm.jl -4.0 $2 $3 $4 $5 0.05 2000 $6 $7 $8 $9 $1 \
    > $9/log_n$1_L$3x$4_b$5_s$8.txt 2>&1 &
  sleep 5
}
# --- 1: 4x8 at n=0.5
for b in 25.0 20.0 15.0 10.0; do for s in 1 2; do job 0.5 -0.763 8 4 $b 30000 50 $s data/stage2d; done; done
# --- 2a: n=7/8, T_KT scan
for b in 12.5 10.0 8.7 7.4 6.25; do for s in 1 2 3 4; do job 0.875 -0.25 16 16 $b 6000 20 $s data/stage3; done; done
for b in 12.5 10.0 8.7 7.4 6.25 5.0; do for s in 1 2; do job 0.875 -0.25 12 12 $b 10000 50 $s data/stage3; done; done
for b in 12.5 10.0 8.7 7.4 6.25 5.0; do for s in 1 2; do job 0.875 -0.25 8 8 $b 20000 50 $s data/stage3; done; done
# --- 2b: n=7/8, T -> 0 references
for b in 30.0 25.0 20.0 15.0; do for s in 1 2 3 4; do job 0.875 -0.25 8 8 $b 15000 50 $s data/stage3; done; done
for b in 30.0 20.0 15.0 10.0; do for s in 1 2; do job 0.875 -0.25 8 4 $b 30000 50 $s data/stage3; done; done
for b in 30.0 20.0 15.0 10.0; do for s in 1 2; do job 0.875 -0.25 4 4 $b 40000 50 $s data/stage3; done; done
wait
echo ALLDONE $(date)
