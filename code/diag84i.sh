#!/bin/bash
ROOT="$(cd "$(dirname "$0")/.." && pwd)"   # project root (from the script location)
# discrete Ising fields + Metropolis: 4x4 5+5 U=8 vs ED -17.510; 4x8 14+14 U=8 vs HFDS -24.426
source ~/anaconda3/etc/profile.d/conda.sh; conda activate NetKet; export JAX_PLATFORMS=cpu
cd $ROOT/vafqmc
C="--chains 4096 --burn 200 --sweeps 2 --chunk 512 --neval 32 --seed 3"
for tl in "1.0 8" "2.0 16" "2.5 20"; do set -- $tl
python vafqmc_ising.py 4 4 5 5 8.0 i44_tau$1 --L $2 --tau $1 $C > i44_tau$1.out 2>&1; done
for tl in "0.5 4" "1.0 8" "1.5 12"; do set -- $tl
python vafqmc_ising.py 4 8 14 14 8.0 i48_tau$1 --L $2 --tau $1 $C > i48_tau$1.out 2>&1; done
date > diag84i.done
