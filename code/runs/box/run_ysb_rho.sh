#!/bin/bash
# Box, 21.12.2026: Xu point 16x8 (56+56, twist (0,-0.5) = APBC-y), half-filled stripe P=8: local (rho_a) and transverse (rho_q 1) stiffness of
# stripe + pairing (ysb) and, same settings, of the unpaired stripe (ys8n = ys8 converted, Delta 0) as reference. Evaluation only.
cd "$(dirname "$0")"
source ~/anaconda3/etc/profile.d/conda.sh; conda activate NetKet
export JAX_PLATFORMS=cuda XLA_PYTHON_CLIENT_PREALLOCATE=false VAFQMC_QR=2 JAX_DEFAULT_MATMUL_PRECISION=highest
C="16 8 56 56 8.0 --tp -0.2 --nambu --stripe 8 --stripe_dir x --mf 4 --tau 0.5 --nproj 16 --n0 112 --f32 --ndev 1 --chains 512 --nsub 4 --tsx 0 --tsy -0.5 --mu_center 0.1"
R="--chunk 8 --iters 0 --burn 100 --rho_a --rho_q 1"
rm -f all.done
python -u vafqmc_par.py $C --chunk 8 --iters 0 --burn 5 --neval 2 --rho_a --rho_q 1 --init ysb.pkl --seed 1 smoke > smoke.out 2>&1
python -u vafqmc_par.py $C $R --neval 120 --init ysb.pkl  --seed 6101 ysbr > ysbr.out 2>&1
python -u vafqmc_par.py $C $R --neval 120 --init ys8n.pkl --seed 6102 ysnr > ysnr.out 2>&1
date > all.done
