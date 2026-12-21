#!/bin/bash
# 21.12. 14:40 stiffness of stripe + pairing (xsb) on 12x12 at twist (0, 0.13), x and y, burn-in centring
rm -f pulled
cd /workspace/ahm; source env.sh
export JAX_PLATFORMS=cuda XLA_PYTHON_CLIENT_PREALLOCATE=false VAFQMC_QR=2
X="12 12 63 63 8.0 --tp -0.2 --nambu --mf 4 --tau 0.5 --nproj 16 --n0 126 --f32 --chains 512 --nsub 4 --every 10 --tsx 0 --tsy 0.13"
[ -f xsbr.json ] || { echo "xsbr $(date -u)" >> job.log; python -u vafqmc_par.py $X --stripe 12 --stripe_dir x --init xsb.pkl --mu_center 0.1 --chunk 8 --iters 0 --neval 120 --rho_a --burn 100 --seed 6301 xsbr > xsbr.out 2>&1; }
echo "xsbr done $(date -u)" >> job.log
