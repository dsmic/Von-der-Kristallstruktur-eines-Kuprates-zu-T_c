#!/bin/bash
ROOT="$(cd "$(dirname "$0")/.." && pwd)"   # project root (from the script location)
# diagnosis: 4x8 tau 1.0/1.5 below/above exact? new seed, more rounds, chain blocking; 4x4 5+5 tau 2.5 vs ED -17.510
source ~/anaconda3/etc/profile.d/conda.sh; conda activate NetKet; export JAX_PLATFORMS=cpu
cd $ROOT/vafqmc
python vafqmc.py 4 4 5 5 8.0 d44_tau2.5 --L 20 --tau 2.5 --chains 4096 --iters 0 --burn 100 --chunk 512 --neval 32 --seed 1 > d44_tau2.5.out 2>&1
for tl in "1.5 12" "1.0 8"; do set -- $tl
  python vafqmc.py 4 8 14 14 8.0 d48_tau$1 --L $2 --tau $1 --chains 4096 --iters 0 --burn 100 --chunk 512 --neval 32 --seed 1 > d48_tau$1.out 2>&1; done
date > diag84.done
