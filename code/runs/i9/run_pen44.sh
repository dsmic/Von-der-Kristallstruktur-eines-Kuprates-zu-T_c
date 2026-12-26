#!/bin/bash
# 24.12.2026 (i9): Xu 4x4, does a sign penalty in the training give a better stiffness (best response factor) at equal sign? tau 1.0 with --sign_target 0.7 / 0.85 against tau 0.75 without penalty.
# Known without penalty: <s> 0.93 (tau 0.5) rho 0.075(1); <s> 0.43 (tau 1.0) 0.063(2); exact 0.0588. Reading fixed beforehand: worthwhile if clearly below the unpenalised states at the same sign.
cd "$(dirname "$0")/../.."; O=../data/nqs/resp44; D=../data/nqs/i9_hg44; PY=${PY:-python}; export JAX_PLATFORMS=cpu XLA_FLAGS=--xla_force_host_platform_device_count=12 VAFQMC_QR=2
while [ -n "$1" ] && kill -0 $1 2>/dev/null; do sleep 20; done
$PY init_layers.py $D/vxu_t1.0.pkl $O/ini1 5
one() { local T=$O/$2 C="taskset -c $(($1 * 12))-$(($1 * 12 + 11)) nice $PY -u vafqmc_par.py 4 4 7 7 8.0 --tp -0.2 --mf $3 --tau $4 --chains 384"; local i=$5; shift 5
  [ -f $T.json ] || $C --nsub 4 --iters 250 --lr 0.1 --sr_eps 0.01 --kl 0.01 --maxstep 0.05 --decay 150 --navg 60 --phi_gap 0.03 --every 50 --neval 0 --init $i --seed 31 "$@" $T > $T.out 2>&1
  $C --chunk 32 --iters 0 --burn 100 --neval 2500 --rho_a --rho_fac --flipavg --init $T.pkl --seed 32 ${T}_ev > ${T}_ev.out 2>&1; }
( one 0 pen70_xu 6 1.0 $D/vxu_t1.0.pkl --sign_target 0.7; one 0 pen85_xu 6 1.0 $D/vxu_t1.0.pkl --sign_target 0.85 ) & ( one 1 t075_xu 5 0.75 $O/ini15.pkl; one 1 pen0_xu 6 1.0 $D/vxu_t1.0.pkl ) & wait
date; for t in t075_xu pen0_xu pen70_xu pen85_xu; do echo "$t: $(grep -h ^final $O/${t}_ev.out)"; $PY fac_ana.py $O/${t}_ev.json; done
