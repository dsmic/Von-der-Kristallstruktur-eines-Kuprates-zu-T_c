#!/bin/bash
ROOT="$(cd "$(dirname "$0")/.." && pwd)"   # project root (from the script location)
# Stage 3b (2026-11-23): extra T ~ 0.15, 0.14 (beta 6.65, 7.15: multiples of dtau=0.05) at n = 7/8.
cd $ROOT
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 JULIA_NUM_THREADS=1
MAXJ=${MAXJ:-23}
echo "start $(date) MAXJ=$MAXJ"
job() { # n mu0 Lx Ly beta nmeas nbins sid outdir
  while [ "$(pgrep -c -f 'run_ahm.jl')" -ge "$MAXJ" ]; do sleep 120; done
  echo "launch $(date +%a_%H:%M) n=$1 L=$3x$4 b=$5 meas=$6 s=$8"
  julia --project=code/jl code/jl/run_ahm.jl -4.0 $2 $3 $4 $5 0.05 2000 $6 $7 $8 $9 $1 \
    > $9/log_n$1_L$3x$4_b$5_s$8.txt 2>&1 &
  sleep 5
}
for b in 6.65 7.15; do for s in 1 2 3 4; do job 0.875 -0.25 16 16 $b 6000 20 $s data/stage3; done; done
for b in 6.65 7.15; do for s in 1 2; do job 0.875 -0.25 12 12 $b 10000 50 $s data/stage3; done; done
for b in 6.65 7.15; do for s in 1 2; do job 0.875 -0.25 8 8 $b 20000 50 $s data/stage3; done; done
wait
echo ALLDONE $(date)
