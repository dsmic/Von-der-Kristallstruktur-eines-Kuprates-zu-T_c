#!/bin/bash
# 20.12. 22:15 diagnosis of the low sign of yb evaluations (16x8, s = 0.011 at twist (0.25, 0.167)): (a) burn-in mu centering, (b) projected sampling
cd /workspace/ahm; source env.sh
export JAX_PLATFORMS=cuda XLA_PYTHON_CLIENT_PREALLOCATE=false VAFQMC_QR=2
C="16 8 56 56 8.0 --tp -0.2 --nambu --mf 4 --tau 0.5 --nproj 16 --n0 112 --f32 --chains 512 --nsub 4 --every 10 --init yb.pkl --tsx 0.25 --tsy 0.167 --chunk 32 --iters 0"
echo "dA $(date -u)" >> job.log; python -u vafqmc_par.py $C --burn 100 --mu_center 0.1 --neval 40 --seed 5601 dA > dA.out 2>&1
echo "dB $(date -u)" >> job.log; python -u vafqmc_par.py $C --burn 30 --psample --kdelay 12 --cchunk 32 --neval 20 --seed 5602 dB > dB.out 2>&1
echo "diag done $(date -u)" >> job.log
