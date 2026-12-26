#!/bin/bash
# box, 25./26.12.2026: do two response factors at short projection predict what a longer projection gives? 8x8, 28+28 electrons (doping 1/8 as on 4x4 and 12x12), unpaired, Xu and Hg hoppings, boundaries with a closed shell: Hg APBC/APBC (gap 0.25), Xu PBC/APBC (0.10),
# Sampling with --allflip (4x4, tau 1: error 0.0075 instead of 0.0123 without and 0.0134 with --flipavg). U 8. The propagator strength is fixed to 1 (alpha:0, c), so tau is the effective projection time: 0.42 (4 steps), 0.70 (6), 1.0 (8); every state trained 250 iterations.
# 0.42 and 0.70 with two factors (--rho_fac2, includes one factor), 1.0 with one factor; the rest of the time (HMAX hours) is shared by 0.70 and 1.0. Reading fixed beforehand: two factors at 0.42 correspond to one factor
# at ~0.8 in the ideal case; the test is passed if two factors (0.42) <= one factor (0.70) within the errors and two factors (0.42) and (0.70) agree. Starts after run_free.sh.
cd ~/tmp/b8x8; until [ -f ../free/free.done ]; do sleep 20; done; t0=$(date +%s)
export XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_MEM_FRACTION=0.95 VAFQMC_QR=2 JAX_PLATFORMS=cuda; PY=${PY:-python}
r() { local N=$1 cs=$2; shift 2; [ -f $N.json ] && return; for ch in $cs; do echo "$N chunk $ch $(date +%d.%H:%M)" >> b8.log; $PY -u vafqmc_par.py 8 8 28 28 8.0 --f32 --ndev 1 --chains 512 "$@" --chunk $ch $N > $N.out 2>&1 < /dev/null; [ -f $N.json ] && break; mv $N.out $N.failed$ch.txt; done; }
T="--sr_eps 0.01 --kl 0.01 --maxstep 0.05 --lr 0.1 --decay 150 --navg 50 --phi_gap 0.03 --iters 250 --every 25 --burn 200 --neval 0 --nsub 4 --freeze alpha:0,c"
declare -A H=([xu]="--tp -0.2 --tpp 0.0 --apbcy" [hg]="--tp -0.19 --tpp 0.18 --apbcx --apbcy")
for v in "0.42 4" "0.70 6" "1.0 8"; do set -- $v; for s in hg xu; do r t_${s}_$1 "64 32 16" ${H[$s]} --mf $2 --tau $1 $T --init i$s$2.pkl --seed 41; done; done
ev() { r e_$1_$2_$5 "32 16 8" ${H[$1]} --mf $3 --tau $2 --iters 0 --burn 150 --neval $6 --nsub 4 --rho_a $4 --allflip --dump --init t_$1_$2.pkl --seed $((5000 + 10 * $5 + $3)); }
for k in 1 2; do for s in hg xu; do ev $s 0.42 4 --rho_fac2 $k 200; ev $s 0.70 6 --rho_fac2 $k 300; [ $k = 1 ] && ev $s 1.0 8 --rho_fac $k 300; done; done; date > b8a.done
for k in $(seq 2 60); do for s in hg xu; do [ $(($(date +%s) - t0)) -gt $((${HMAX:-14} * 3600)) ] && break 2; ev $s 0.70 6 --rho_fac2 $((k + 1)) 600; ev $s 1.0 8 --rho_fac $k 600; done; done; date > b8.done
