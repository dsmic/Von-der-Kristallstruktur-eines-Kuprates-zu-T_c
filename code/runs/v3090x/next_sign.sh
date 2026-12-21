#!/bin/bash
# 20.12. 23:55 sign/training-quality check 16x8: retrain the BCS state (yb2) with adaptive batches (nsub up to 16 when <s> drops),
# then evaluate yb, yb2 and the normal state at the training twist (0.094, 0.074) with burn-in centring, 160 measurements.
rm -f pulled
cd /workspace/ahm; source env.sh
export JAX_PLATFORMS=cuda XLA_PYTHON_CLIENT_PREALLOCATE=false VAFQMC_QR=2
C="16 8 56 56 8.0 --tp -0.2 --nambu --mf 4 --tau 0.5 --nproj 16 --n0 112 --f32 --chains 512 --nsub 4 --burn 200 --every 10"
[ -f yb2.json ] || { echo "yb2 $(date -u)" >> job.log; python -u vafqmc_par.py $C --init yc2n_b.pkl --tsx 0.094 --tsy 0.074 --mu_center 0.1 --nsub_max 16 --chunk 32 --sr_eps 0.01 --kl 0.01 --maxstep 0.05 --phi_gap 0.0 --lr 0.1 --decay 150 --navg 30 --iters 150 --neval 0 --seed 5901 yb2 > yb2.out 2>&1; }
echo "0.094 0.074" | python mu_twists.py yc2n_n.pkl 16 8 112 > mu_t0.txt; read sx sy mu gap < mu_t0.txt
EV="--chunk 32 --iters 0 --neval 160 --pair --burn 100 --tsx 0.094 --tsy 0.074"
[ -f yn_t0.json ] || { echo "yn_t0 $(date -u)" >> job.log; python -u vafqmc_par.py $C $EV --init yc2n_n.pkl --set alpha0:3=$mu --seed 5902 yn_t0 > yn_t0.out 2>&1; }
for T in yb yb2; do [ -f $T.json ] && [ ! -f ${T}_t0.json ] && { echo "${T}_t0 $(date -u)" >> job.log; python -u vafqmc_par.py $C $EV --mu_center 0.1 --init $T.pkl --seed 590$RANDOM ${T}_t0 > ${T}_t0.out 2>&1; }; done
echo "sign check done $(date -u)" >> job.log
