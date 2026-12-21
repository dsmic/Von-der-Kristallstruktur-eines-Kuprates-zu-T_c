#!/bin/bash
# 19.12.2026 vast RTX 3080 20 GB (ssh1.vast.ai:18381, 210/320 W): Roth et al. (arXiv:2511.07566) reproduction test:
# 12x12 PBC, U = 4, t' = 0, 60+60 (delta = 1/6); number-projected d-wave BCS VAFQMC (fused), N0 = 120, Nq = 16 (half grid, Var(N) ~29),
# mu0 -0.45, maxstep 0.05, lr 0.1, 150 it; R1 Delta0 = 0.2, R2 Delta0 = 0.5 (Roth's best start); eval --pair --rho_a --rho_q 1.
# Reference (Roth NQS): SC E/N -1.0751(1), stripe -1.0700(2). Afterwards idle20.sh (next.sh queue, destroy after 20 min idle if pulled).
cd /workspace/ahm
while [ ! -f setup.done ]; do [ -f setup.failed ] && exit 1; sleep 20; done
source env.sh
export JAX_PLATFORMS=cuda XLA_PYTHON_CLIENT_PREALLOCATE=false VAFQMC_QR=2
C="12 12 60 60 4.0 --nambu --mf 4 --tau 0.5 --mu0 -0.45 --af0 0.0 --nproj 16 --n0 120 --f32 --chains 512 --chunk 16 --nsub 4 --sr_eps 0.01 --kl 0.01 --maxstep 0.05 --burn 200 --every 10 --phi_gap 0.03"
for D in 0.2 0.5; do
  T=roth_d$D
  [ -f $T.json ] || { echo "$T $(date -u)" >> job.log; python -u vafqmc_par.py $C --dd0 $D --lr 0.1 --decay 150 --navg 30 --iters 150 --neval 0 --seed 97$RANDOM $T > $T.out 2>&1; }
  [ -f $T.json ] && [ ! -f ${T}_ev.json ] && { echo "${T}_ev $(date -u)" >> job.log; python -u vafqmc_par.py $C --dd0 $D --init $T.pkl --iters 0 --neval 160 --pair --rho_a --rho_q 1 --seed 98$RANDOM ${T}_ev > ${T}_ev.out 2>&1; }
done
echo "done $(date -u)" >> job.log; date > job3080c.done
exec bash idle20.sh
