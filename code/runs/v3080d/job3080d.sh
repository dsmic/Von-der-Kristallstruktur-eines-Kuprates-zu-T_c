#!/bin/bash
# 19.12.2026 vast 3080 (20 GB): closed-shell SC test 12x12 APBC-x U 4 t' 0. Box runs cs_sc (58); here cs_free (58, fair calibration: only Delta0 0.02 and
# propagator Delta frozen), then 62+62 (gap 0.096, free rho_T/D -0.21): cs62_sc (Delta0 start 0.2) and cs62_free. mu0 so that <N> of the start BCS = N0.
cd /workspace/ahm
while [ ! -f setup.done ]; do [ -f setup.failed ] && exit 1; sleep 20; done
source env.sh
export JAX_PLATFORMS=cuda XLA_PYTHON_CLIENT_PREALLOCATE=false VAFQMC_QR=2
TR="--chunk 16 --sr_eps 0.01 --kl 0.01 --maxstep 0.05 --phi_gap 0.03 --lr 0.1 --decay 150 --navg 30 --iters 150 --neval 0"
run() {  # T base extra
  T=$1; B=$2; X=$3
  [ -f $T.json ] || { echo "$T $(date -u)" >> job.log; python -u vafqmc_par.py $B $X $TR --seed 6$RANDOM $T > $T.out 2>&1; }
  [ -f $T.json ] && [ ! -f ${T}_pair.json ] && { echo "${T}_pair $(date -u)" >> job.log; python -u vafqmc_par.py $B $X --init $T.pkl --chunk 32 --iters 0 --neval 160 --pair --seed 7$RANDOM ${T}_pair > ${T}_pair.out 2>&1; }
  [ -f $T.json ] && [ ! -f ${T}_rho.json ] && { echo "${T}_rho $(date -u)" >> job.log; python -u vafqmc_par.py $B $X --init $T.pkl --chunk 8 --iters 0 --neval 160 --rho_a --rho_q 1 --seed 8$RANDOM ${T}_rho > ${T}_rho.out 2>&1; }
}
C58="12 12 58 58 4.0 --apbcx --nambu --mf 4 --tau 0.5 --af0 0.0 --nproj 16 --n0 116 --f32 --chains 512 --nsub 4 --burn 200 --every 10"
C62="12 12 62 62 4.0 --apbcx --nambu --mf 4 --tau 0.5 --af0 0.0 --nproj 16 --n0 124 --f32 --chains 512 --nsub 4 --burn 200 --every 10"
run cs_free   "$C58" "--mu0 -0.45892 --dd0 0.02 --freeze alpha0:4,alpha:4,alpha:5 --sign_target 0.1"
run cs62_sc   "$C62" "--mu0 -0.42053 --dd0 0.2 --freeze alpha:4 --sign_target 0.1"
run cs62_free "$C62" "--mu0 -0.37521 --dd0 0.02 --freeze alpha0:4,alpha:4,alpha:5 --sign_target 0.1"
echo "done $(date -u)" >> job.log; date > job3080d.done
exec bash idle20.sh
