#!/bin/bash
# 20.12.2026 22:00 Xu test 12x12: stiffness d<J>/dA (twisted base) of the paired state xb at all 10 twists, then the unpaired xn at 4 twists.
# Paired: local curvature of its (gapped) branch = superfluid weight if xb is below xn at every twist; unpaired: Drude-like local curvature.
rm -f pulled
cd /workspace/ahm; source env.sh
export JAX_PLATFORMS=cuda XLA_PYTHON_CLIENT_PREALLOCATE=false VAFQMC_QR=2
C="12 12 63 63 8.0 --tp -0.2 --nambu --mf 4 --tau 0.5 --nproj 16 --n0 126 --f32 --chains 512 --nsub 4 --burn 100 --every 10"
RV="--chunk 4 --iters 0 --neval 120 --rho_a"
while read sx sy mu gap; do
  [ -f xb.json ] && [ ! -f xbr_${sx}_${sy}.json ] && { echo "xbr_${sx}_${sy} $(date -u)" >> job.log; python -u vafqmc_par.py $C $RV --init xb.pkl --tsx $sx --tsy $sy --seed 44$RANDOM xbr_${sx}_${sy} > xbr_${sx}_${sy}.out 2>&1; }
done < mu_n.txt
head -4 mu_n.txt | while read sx sy mu gap; do
  [ ! -f xnr_${sx}_${sy}.json ] && { echo "xnr_${sx}_${sy} $(date -u)" >> job.log; python -u vafqmc_par.py $C $RV --init xc2n_n.pkl --set alpha0:3=$mu --tsx $sx --tsy $sy --seed 45$RANDOM xnr_${sx}_${sy} > xnr_${sx}_${sy}.out 2>&1; }
done
echo "rho done $(date -u)" >> job.log
