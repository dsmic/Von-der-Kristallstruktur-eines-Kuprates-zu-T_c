#!/bin/bash
# 21.12. 01:40: first the stripe check on 12x12 PBC 63+63 (U 8, t' -0.2): spin period 12 / charge period 6 (stripe filling 0.75, Xu's range),
# canonical, same BC as xc (homogeneous E/N -0.734465(80)); 16x8 showed half-filled stripes 0.016/site below the homogeneous state.
rm -f pulled
cd /workspace/ahm; source env.sh
export JAX_PLATFORMS=cuda XLA_PYTHON_CLIENT_PREALLOCATE=false VAFQMC_QR=2
for dir in x; do
  H="12 12 63 63 8.0 --tp -0.2 --af 0.1 --f32 --chains 512 --chunk 64 --nsub 4 --sr_eps 0.01 --kl 0.01 --maxstep 1 --mf 4 --tau 0.5 --burn 200 --every 10 --phi_gap 0.03 --stripe 12 --stripe_dir $dir --stripe_m0 0.5 --stripe_v0 0.2"
  T=xs12; [ -f $T.json ] || { echo "$T $(date -u)" >> job.log; python -u vafqmc_par.py $H --lr 0.3 --decay 150 --kl_decay --iters 300 --navg 50 --neval 0 --seed 4712 $T > $T.out 2>&1; }
  [ -f $T.json ] && [ ! -f ${T}_ev.json ] && { echo "${T}_ev $(date -u)" >> job.log; python -u vafqmc_par.py $H --init $T.pkl --iters 0 --neval 120 --pair --corr --seed 4713 ${T}_ev > ${T}_ev.out 2>&1; }
done
C="12 12 63 63 8.0 --tp -0.2 --nambu --mf 4 --tau 0.5 --nproj 16 --n0 126 --f32 --chains 512 --nsub 4 --burn 100 --every 10"
RV="--chunk 4 --iters 0 --neval 120 --rho_a"
while read sx sy mu gap; do
  [ -f xb.json ] && [ ! -f xbr_${sx}_${sy}.json ] && { echo "xbr_${sx}_${sy} $(date -u)" >> job.log; python -u vafqmc_par.py $C $RV --init xb.pkl --tsx $sx --tsy $sy --seed 44$RANDOM xbr_${sx}_${sy} > xbr_${sx}_${sy}.out 2>&1; }
done < mu_n.txt
head -4 mu_n.txt | while read sx sy mu gap; do
  [ ! -f xnr_${sx}_${sy}.json ] && { echo "xnr_${sx}_${sy} $(date -u)" >> job.log; python -u vafqmc_par.py $C $RV --init xc2n_n.pkl --set alpha0:3=$mu --tsx $sx --tsy $sy --seed 45$RANDOM xnr_${sx}_${sy} > xnr_${sx}_${sy}.out 2>&1; }
done
echo "rho done $(date -u)" >> job.log
