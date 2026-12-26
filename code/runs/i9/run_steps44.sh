#!/bin/bash
# 24.12.2026 (i9): Xu 4x4 at tau 0.5 with 8 and 12 steps instead of 4 (retrained), response factor: how much of the remaining error comes from the coarse time steps? Starts after run_fac44.sh.
cd "$(dirname "$0")/../.."; O=../data/nqs/resp44; D=../data/nqs/i9_hg44; PY=${PY:-python}; export JAX_PLATFORMS=cpu XLA_FLAGS=--xla_force_host_platform_device_count=12 VAFQMC_QR=2
while [ -n "$1" ] && kill -0 $1 2>/dev/null; do sleep 20; done
$PY init_layers.py $D/vxu_t0.5.pkl $O/ini 8 12
one() { local T=$O/n$2_xu_t0.5; C="taskset -c $(($1 * 12))-$(($1 * 12 + 11)) nice $PY -u vafqmc_par.py 4 4 7 7 8.0 --tp -0.2 --mf $2 --tau 0.5"
  $C --chains 384 --nsub 4 --iters 250 --lr 0.1 --sr_eps 0.01 --kl 0.01 --maxstep 0.05 --decay 150 --navg 60 --phi_gap 0.03 --every 50 --neval 0 --init $O/ini$2.pkl --seed 21 $T > $T.out 2>&1
  $C --chains 384 --chunk 32 --iters 0 --burn 100 --neval 1000 --rho_a --rho_fac --flipavg --init $T.pkl --seed 22 ${T}_ev > ${T}_ev.out 2>&1; }
one 0 8 & one 1 12 & wait; for n in 8 12; do echo "n $n: $(grep -h ^final $O/n${n}_xu_t0.5_ev.out)"; $PY fac_ana.py $O/n${n}_xu_t0.5_ev.json; done
