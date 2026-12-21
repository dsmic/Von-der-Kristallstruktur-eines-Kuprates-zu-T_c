#!/bin/bash
ROOT="$(cd "$(dirname "$0")/.." && pwd)"   # project root (from the script location)
# 4x4 5+5 U=8 twist A (complex hopping) vs ED: E(0.1) -17.467221, E(0.2) -17.340297, E(0) -17.510375; ED rho ~0.133-0.135
source ~/anaconda3/etc/profile.d/conda.sh; conda activate NetKet; export JAX_PLATFORMS=cpu
cd $ROOT/vafqmc
C="--chains 4096 --burn 200 --chunk 512 --neval 32 --sweeps 2"
for A in 0.1 0.2; do for tl in "1.0 8" "2.0 16"; do set -- $tl
  python vafqmc_ising.py 4 4 5 5 8.0 t44_A${A}_tau$1 --A $A --L $2 --tau $1 --seed 21 $C > t44_A${A}_tau$1.out 2>&1 &
done; done
wait; date > run44A.done
