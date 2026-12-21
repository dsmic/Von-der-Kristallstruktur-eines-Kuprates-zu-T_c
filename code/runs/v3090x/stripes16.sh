#!/bin/bash
# 20.12. 23:50 stripe check on 16x8 APBC-y 56+56 (U 8, t' -0.2), canonical, same BC as the homogeneous yc (E/N -0.7308(14)):
# ys16 = spin period 16 / charge period 8 (filled stripes), ys8 = spin period 8 / charge period 4 (half-filled). Runs in parallel to job3090.
cd /workspace/ahm; source env.sh
export JAX_PLATFORMS=cuda XLA_PYTHON_CLIENT_PREALLOCATE=false VAFQMC_QR=2
for P in 16 8; do
  H="16 8 56 56 8.0 --tp -0.2 --apbcy --af 0.1 --f32 --chains 512 --chunk 64 --nsub 4 --sr_eps 0.01 --kl 0.01 --maxstep 1 --mf 4 --tau 0.5 --burn 200 --every 10 --phi_gap 0.03 --stripe $P --stripe_dir x --stripe_m0 0.5 --stripe_v0 0.2"
  T=ys$P
  [ -f $T.json ] || { echo "$T $(date -u)" >> stripes.log; python -u vafqmc_par.py $H --lr 0.3 --decay 150 --kl_decay --iters 300 --navg 50 --neval 0 --seed 57$P $T > $T.out 2>&1; }
  [ -f $T.json ] && [ ! -f ${T}_ev.json ] && { echo "${T}_ev $(date -u)" >> stripes.log; python -u vafqmc_par.py $H --init $T.pkl --iters 0 --neval 120 --pair --corr --seed 58$P ${T}_ev > ${T}_ev.out 2>&1; }
done
echo "stripes done $(date -u)" >> stripes.log
