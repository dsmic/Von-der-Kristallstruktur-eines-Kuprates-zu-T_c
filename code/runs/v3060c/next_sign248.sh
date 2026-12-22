#!/bin/bash
# vast RTX 3060 no. 1, 22.12.2026: sign test of the paired state (12x12 parameters xb) on 24x8 at the Xu point (84+84, doping 1/8), two of the PBC/APBC points.
# vafqmc_par_s.py = driver that also prints the two parts of <s>. Estimate from exp(-c N): <s> ~ 0.034 (24x6: 0.080). Energy and P_d only, no stiffness.
rm -f pulled
source env.sh; export XLA_PYTHON_CLIENT_PREALLOCATE=false VAFQMC_QR=2 JAX_PLATFORMS=cuda
C="24 8 84 84 8.0 --tp -0.2 --nambu --mf 4 --tau 0.5 --nproj 16 --n0 168 --f32 --ndev 1 --chains 512 --nsub 4 --mu_center 0.1 --iters 0 --burn 100 --neval 40 --pair --chunk 8 --init xb.pkl"
s=6700
for j in "0 0" "-0.5 -0.5"; do
  set -- $j; T=sg_24x8_$1_$2; s=$((s+1))
  [ -f $T.json ] || { echo "$T $(date -u)" >> job.log; python -u vafqmc_par_s.py $C --tsx=$1 --tsy=$2 --seed $s $T > $T.out 2>&1; }
done
echo "sign248 done $(date -u)" >> job.log
