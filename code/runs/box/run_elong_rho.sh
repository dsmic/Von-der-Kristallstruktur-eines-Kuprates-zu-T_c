#!/bin/bash
# Box, 22.12.2026: q dependence of the transverse stiffness at equal area: paired state xb (Xu point, trained on 12x12, not retrained) on 24x6
# (q = 2pi/24 for the current along y) and 12x12 (q = 2pi/12), at the four PBC/APBC points (no pair momentum). Mean field (code/bdg_rhoT_elongated.py):
# rho_T/rho_a 0.25 (12x12) -> 0.44 (24x6) for a fully superfluid state. Sign test before: <s> 0.08 on both (run_elong_sign.sh).
cd "$(dirname "$0")"; rm -f rho.done
source ~/anaconda3/etc/profile.d/conda.sh; conda activate NetKet
export JAX_PLATFORMS=cuda XLA_PYTHON_CLIENT_PREALLOCATE=false VAFQMC_QR=2 JAX_DEFAULT_MATMUL_PRECISION=highest
C="63 63 8.0 --tp -0.2 --nambu --mf 4 --tau 0.5 --nproj 16 --n0 126 --f32 --ndev 1 --chains 512 --nsub 4 --mu_center 0.1 --iters 0 --burn 100 --neval 120 --rho_a --rho_q 1 --init xb.pkl"
s=6400
for t in "-0.5 -0.5" "0 0" "-0.5 0" "0 -0.5"; do for g in "24 6" "12 12"; do
  set -- $g $t; T=el_$1x$2_$3_$4; s=$((s+1))
  for ch in 4 2; do [ -f $T.json ] || { echo "$T chunk $ch $(date)" >> rho.log; python -u vafqmc_par.py $1 $2 $C --chunk $ch --tsx=$3 --tsy=$4 --seed $s $T > $T.out 2>&1; }; done
done; done
date > rho.done
