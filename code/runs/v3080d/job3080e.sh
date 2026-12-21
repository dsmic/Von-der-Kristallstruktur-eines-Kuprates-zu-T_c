#!/bin/bash
# 20.12.2026 02:00 vast 3080: canonical (unpaired, sign-free) reference for the closed-shell test 12x12 APBC-x 58+58 U 4 t' 0
# (projected cs_free v1/v2 lost <s> -> 0: propagator t 1.9, c 1.4). Then evals: pair+corr, rho.
cd /workspace/ahm
source env.sh
export JAX_PLATFORMS=cuda XLA_PYTHON_CLIENT_PREALLOCATE=false VAFQMC_QR=2
H="12 12 58 58 4.0 --apbcx --af 0.05 --f32 --chains 512 --chunk 64 --nsub 4 --sr_eps 0.01 --kl 0.01 --maxstep 1 --mf 4 --tau 0.5 --burn 200 --every 10 --phi_gap 0.03"
T=cs_can
[ -f $T.json ] || { echo "$T $(date -u)" >> job.log; python -u vafqmc_par.py $H --lr 0.3 --decay 150 --kl_decay --iters 300 --navg 50 --neval 0 --seed 5811 $T > $T.out 2>&1; }
[ -f $T.json ] && [ ! -f ${T}_pair.json ] && { echo "${T}_pair $(date -u)" >> job.log; python -u vafqmc_par.py $H --init $T.pkl --iters 0 --neval 160 --pair --corr --seed 5812 ${T}_pair > ${T}_pair.out 2>&1; }
[ -f $T.json ] && [ ! -f ${T}_rho.json ] && { echo "${T}_rho $(date -u)" >> job.log; python -u vafqmc_par.py $H --init $T.pkl --chunk 16 --iters 0 --neval 160 --rho_a --rho_q 1 --seed 5813 ${T}_rho > ${T}_rho.out 2>&1; }
echo "done $(date -u)" >> job.log; date > job3080e.done
exec bash idle20.sh
