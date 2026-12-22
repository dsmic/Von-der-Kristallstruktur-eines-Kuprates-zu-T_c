#!/bin/bash
# Box, 22.12.2026: replaces the rest of run_elong_rho.sh (user: only 24x6); blocks b run on a vast 3060 (code/runs/v3060c). Waits for the running 12x12 evaluation, then 24x6 at the four PBC/APBC points,
# current along y only (A_y modulated along x, q = 2pi/24), in blocks of 120 batches: blocks a (first (-0.5,-0.5) block exists: el_24x6_-0.5_-0.5) and c.
cd "$(dirname "$0")"; rm -f rho.done
while [ -n "$1" ] && kill -0 "$1" 2>/dev/null; do sleep 20; done
source ~/anaconda3/etc/profile.d/conda.sh; conda activate NetKet
export JAX_PLATFORMS=cuda XLA_PYTHON_CLIENT_PREALLOCATE=false VAFQMC_QR=2 JAX_DEFAULT_MATMUL_PRECISION=highest
C="24 6 63 63 8.0 --tp -0.2 --nambu --mf 4 --tau 0.5 --nproj 16 --n0 126 --f32 --ndev 1 --chains 512 --nsub 4 --mu_center 0.1 --iters 0 --burn 100 --neval 120 --rho_a --rho_q 1 --rho_dir y --chunk 4 --init xb.pkl"
s=6500
for j in "a 0 0" "a -0.5 0" "a 0 -0.5" "c 0 0" "c -0.5 0" "c 0 -0.5" "c -0.5 -0.5"; do
  set -- $j; T=el2_24x6_$2_$3_$1; s=$((s+1))
  [ -f $T.json ] || { echo "$T $(date)" >> rho.log; python -u vafqmc_par.py $C --tsx=$2 --tsy=$3 --seed $s $T > $T.out 2>&1; }
done
date > rho.done
