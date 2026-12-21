#!/bin/bash
# 21.12. 07:30 12x12 stripe check v2: x-stripes leave +-k_y degenerate, 63 (odd) per spin -> phi gap 0. Twist in y (theta_y = 2 pi 0.13,
# canonical --A along y) lifts it. xs12t = stripe spin period 12 / charge period 6, xht = homogeneous at the same twist (reference).
cd /workspace/ahm; source env.sh
export JAX_PLATFORMS=cuda XLA_PYTHON_CLIENT_PREALLOCATE=false VAFQMC_QR=2
AY=0.068068   # 2 pi 0.13 / 12
B="12 12 63 63 8.0 --tp -0.2 --A $AY --twist_dir y --f32 --chains 512 --chunk 64 --nsub 4 --sr_eps 0.01 --kl 0.01 --maxstep 1 --mf 4 --tau 0.5 --burn 200 --every 10 --phi_gap 0.03"
for T in xs12t xht; do
  [ $T = xs12t ] && X="--af 0.1 --stripe 12 --stripe_dir x --stripe_m0 0.5 --stripe_v0 0.2" || X="--af 0.05 --af0 0.0"
  [ -f $T.json ] || { echo "$T $(date -u)" >> job.log; python -u vafqmc_par.py $B $X --lr 0.3 --decay 150 --kl_decay --iters 300 --navg 50 --neval 0 --seed 4714 $T > $T.out 2>&1; }
  [ -f $T.json ] && [ ! -f ${T}_ev.json ] && { echo "${T}_ev $(date -u)" >> job.log; python -u vafqmc_par.py $B $X --init $T.pkl --iters 0 --neval 120 --pair --corr --seed 4715 ${T}_ev > ${T}_ev.out 2>&1; }
done
echo "stripes12b done $(date -u)" >> job.log
