#!/bin/bash
# Box, 22.12.2026: sign test of the 12x12 paired state (xb, Xu point, not retrained) on 24x6 (63+63), at PBC/APBC (no pair momentum), 12x12 for comparison
cd "$(dirname "$0")"; rm -f sign.done
source ~/anaconda3/etc/profile.d/conda.sh; conda activate NetKet
export JAX_PLATFORMS=cuda XLA_PYTHON_CLIENT_PREALLOCATE=false VAFQMC_QR=2 JAX_DEFAULT_MATMUL_PRECISION=highest
C="63 63 8.0 --tp -0.2 --nambu --mf 4 --tau 0.5 --nproj 16 --n0 126 --f32 --ndev 1 --chains 512 --nsub 4 --mu_center 0.1 --iters 0 --burn 60 --neval 12 --chunk 8 --init xb.pkl"
for g in "24 6" "12 12"; do for t in "0 0" "-0.5 0" "0 -0.5" "-0.5 -0.5"; do
  set -- $g $t; T=sg_$1x$2_$3_$4
  [ -f $T.json ] || python -u vafqmc_par.py $1 $2 $C --tsx=$3 --tsy=$4 --seed 6301 $T > $T.out 2>&1
done; done
date > sign.done
