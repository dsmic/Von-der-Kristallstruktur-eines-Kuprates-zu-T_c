#!/bin/bash
ROOT="$(cd "$(dirname "$0")/.." && pwd)"   # project root (from the script location)
# 4x8 PBC 14+14 U=8 t'=0 (varbench HFDS -24.426(2), NQS -24.415(4)); pure projection scan, then optimisation at short tau
source ~/anaconda3/etc/profile.d/conda.sh; conda activate NetKet; export JAX_PLATFORMS=cpu
cd $ROOT/vafqmc
for tl in "0.5 4" "1.0 8" "1.5 12"; do set -- $tl
  python vafqmc.py 4 8 14 14 8.0 p48_tau$1 --L $2 --tau $1 --chains 4096 --iters 0 --burn 50 --chunk 512 --neval 8 > p48_tau$1.out 2>&1; done
python vafqmc.py 4 8 14 14 8.0 o48_t05 --L 4 --tau 0.5 --chains 4096 --iters 300 --every 20 --burn 50 --chunk 512 --lr 5e-4 --neval 16 > o48_t05.out 2>&1
date > run84.done
