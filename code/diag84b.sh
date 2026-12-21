#!/bin/bash
ROOT="$(cd "$(dirname "$0")/.." && pwd)"   # project root (from the script location)
# regularised guide g = sqrt(O^2 + eps^2 B^2), eps relative to median |O|/B; vs ED 4x4 5+5 U=8 -17.510 and 4x8 HFDS -24.426
source ~/anaconda3/etc/profile.d/conda.sh; conda activate NetKet; export JAX_PLATFORMS=cpu
cd $ROOT/vafqmc
C="--chains 4096 --iters 0 --burn 100 --chunk 512 --neval 32 --seed 2"
python vafqmc.py 4 4 5 5 8.0 g44_tau0.5_e0.3 --L 4 --tau 0.5 --eps -0.3 $C > g44_tau0.5_e0.3.out 2>&1
for e in 0.3 1.0; do
python vafqmc.py 4 4 5 5 8.0 g44_tau2.5_e$e --L 20 --tau 2.5 --eps -$e --dt 0.05 --nleap 20 $C > g44_tau2.5_e$e.out 2>&1; done
for tl in "1.0 8" "1.5 12"; do set -- $tl
python vafqmc.py 4 8 14 14 8.0 g48_tau$1_e0.3 --L $2 --tau $1 --eps -0.3 $C > g48_tau$1_e0.3.out 2>&1; done
date > diag84b.done
