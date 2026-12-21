#!/bin/bash
# 20.12.2026 box: closed-shell 12x12 APBC-x 58+58 U 4 t' 0, projected Nambu with gauge centering (--mu_center 0.1, Nq 8, reweighting).
# c2n_sc: canonical optimum (cs_can -> Nambu, Delta0 0.02, propagator mu shifted -1.4 = centered), pairing free -> stability test against pairing.
# c2n_free: same start, Delta0 and propagator Delta frozen (projected normal state; must reproduce canonical E/N -1.0948).
# bcs_sc: fresh BCS start Delta0 0.2 (mu0 -0.52322). Then pair evals, then rho evals.
source ~/anaconda3/etc/profile.d/conda.sh; conda activate NetKet; cd ~/tmp/psample
export JAX_PLATFORMS=cuda XLA_PYTHON_CLIENT_PREALLOCATE=false VAFQMC_QR=2
C="12 12 58 58 4.0 --apbcx --nambu --mf 4 --tau 0.5 --af0 0.0 --nproj 8 --n0 116 --f32 --chains 512 --nsub 4 --burn 100 --every 10 --mu_center 0.1"
TR="--chunk 16 --sr_eps 0.01 --kl 0.01 --maxstep 0.05 --phi_gap 0.0 --lr 0.1 --decay 150 --navg 30 --iters 150 --neval 0"
declare -A X=( [c2n_sc]="--init cs_c2n_m-1.4.pkl" [c2n_free]="--init cs_c2n_m-1.4.pkl --freeze alpha0:4,alpha:5" [bcs_sc]="--mu0 -0.52322 --dd0 0.2" )
for T in c2n_sc c2n_free bcs_sc; do
  [ -f $T.json ] || { echo "$T $(date)" >> job.log; python -u vafqmc_par.py $C ${X[$T]} $TR --seed 71$RANDOM $T > $T.out 2>&1; }
  [ -f $T.json ] && [ ! -f ${T}_pair.json ] && { echo "${T}_pair $(date)" >> job.log; python -u vafqmc_par.py $C ${X[$T]} --init $T.pkl --chunk 16 --iters 0 --neval 160 --pair --seed 72$RANDOM ${T}_pair > ${T}_pair.out 2>&1; }
done
for T in c2n_sc c2n_free bcs_sc; do
  [ -f $T.json ] && [ ! -f ${T}_rho.json ] && { echo "${T}_rho $(date)" >> job.log; python -u vafqmc_par.py $C ${X[$T]} --init $T.pkl --chunk 4 --iters 0 --neval 160 --rho_a --rho_q 1 --seed 73$RANDOM ${T}_rho > ${T}_rho.out 2>&1; }
done
echo "done $(date)" >> job.log; date > runps.done
sleep 600; pgrep -f "^python -u vafqmc|^python vafqmc|^python -u nqs|^python -u check" > /dev/null || sudo -n /usr/bin/systemctl poweroff
