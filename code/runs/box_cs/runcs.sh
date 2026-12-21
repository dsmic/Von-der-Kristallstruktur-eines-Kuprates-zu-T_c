#!/bin/bash
# 19.12.2026 box: closed-shell SC test 12x12 APBC-x 58+58 (gap 0.068, free rho_T/D -0.285), U 4, t' 0.
# v2 (20.12. 00:30): propagator mu (alpha:4, near-gauge for the projected state) frozen + --sign_target 0.1: v1 lost the N0 sector (<s> -> 0).
# cs_sc: projected d-BCS trained (Delta0 start 0.2, mu0 -0.52322 -> <N> 116); cs_free: fair calibration, only Delta0 (0.02) and propagator Delta frozen (mu0 -0.45892 -> <N> 116).
source ~/anaconda3/etc/profile.d/conda.sh; conda activate NetKet; cd ~/tmp/roth_cs
export JAX_PLATFORMS=cuda XLA_PYTHON_CLIENT_PREALLOCATE=false VAFQMC_QR=2
C="12 12 58 58 4.0 --apbcx --nambu --mf 4 --tau 0.5 --af0 0.0 --nproj 16 --n0 116 --f32 --chains 512 --nsub 4 --burn 200 --every 10"
TR="--chunk 16 --sr_eps 0.01 --kl 0.01 --maxstep 0.05 --phi_gap 0.03 --lr 0.1 --decay 150 --navg 30 --iters 150 --neval 0"
SC="--mu0 -0.52322 --dd0 0.2 --freeze alpha:4 --sign_target 0.1"
FR="--mu0 -0.45892 --dd0 0.02 --freeze alpha0:4,alpha:4,alpha:5 --sign_target 0.1"
[ -f cs_sc.json ]   || { echo "cs_sc $(date)" >> job.log;   python -u vafqmc_par.py $C $SC $TR --seed 5801 cs_sc > cs_sc.out 2>&1; }
[ -f cs_free.json ] || { echo "cs_free $(date)" >> job.log; python -u vafqmc_par.py $C $FR $TR --seed 5802 cs_free > cs_free.out 2>&1; }
for T in cs_sc cs_free; do [ "$T" = cs_sc ] && P="$SC" || P="$FR"
  [ -f $T.json ] && [ ! -f ${T}_pair.json ] && { echo "${T}_pair $(date)" >> job.log; python -u vafqmc_par.py $C $P --init $T.pkl --chunk 16 --iters 0 --neval 160 --pair --seed 5803 ${T}_pair > ${T}_pair.out 2>&1; }
done
for T in cs_sc cs_free; do [ "$T" = cs_sc ] && P="$SC" || P="$FR"
  [ -f $T.json ] && [ ! -f ${T}_rho.json ] && { echo "${T}_rho $(date)" >> job.log; python -u vafqmc_par.py $C $P --init $T.pkl --chunk 4 --iters 0 --neval 160 --rho_a --rho_q 1 --seed 5804 ${T}_rho > ${T}_rho.out 2>&1; }
done
echo "done $(date)" >> job.log; date > runcs.done
sleep 600; pgrep -f "^python -u vafqmc|^python vafqmc|^python -u nqs|^python -u check" > /dev/null || sudo -n /usr/bin/systemctl poweroff
