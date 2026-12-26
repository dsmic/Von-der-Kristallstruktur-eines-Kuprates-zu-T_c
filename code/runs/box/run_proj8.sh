#!/bin/bash
# box, 26.12.2026: how far does the stiffness of VAFQMC fall with the projection time? 8x8, 56 electrons (doping 1/8), t' = t'' = 0, U 8, homogeneous d-wave paired state (start: 12x12 state t_wa, rho 0.071 there).
# Effective projection times 1.2135 tau = 0.42, 0.53, 0.64, 0.74 with the same step length (4 ... 7 steps; alpha:0 and c frozen), parameters retrained for every time at the twist (0.222, 0.062); then one response
# factor at the three PBC/APBC boundaries, propagator mu corrected with <N> of the previous run. Rounds until HMAX hours, more runs for the longer times.
# Reading fixed beforehand: boundary mean (mixed counts twice) at every time; extrapolation rho_inf + a exp(-b t) with b between 1.5 and 5 as range. rho_inf <= 0.045: the projection explains the gap to cluster DMFT
# (0.034-0.040); >= 0.055: it does not.
cd ~/tmp/pb8; export XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_MEM_FRACTION=0.95 VAFQMC_QR=2 JAX_PLATFORMS=cuda; PY=${PY:-python}; HMAX=${HMAX:-14}; t0=$(date +%s)
C="8 8 28 28 8.0 --nambu --f32 --ndev 1 --chains 512 --nsub 4"
run() { local T=$1 cs=$2; shift 2; [ -f $T.json ] && return; for ch in $cs; do echo "$T chunk $ch $(date +%d.%H:%M)" >> pb8.log; $PY -u vafqmc_par.py $C "$@" --chunk $ch $T > $T.out 2>&1 < /dev/null; [ -f $T.json ] && break; mv $T.out $T.failed$ch.txt; done; }
newmu() { $PY -c "import json; print(round($2 + max(-2.5, min(2.5, (56 - json.load(open('$1.json'))['N']) / 2.9)), 4))"; }
declare -A TAU=([4]=0.35 [5]=0.4375 [6]=0.525 [7]=0.6125); I=s4.pkl; mu=-2.8885
for n in 4 5 6 7; do
  if [ ! -f t$n.json ]; then for k in 1 2 3; do run k${n}_$k "128 64 32" --mf $n --tau ${TAU[$n]} --iters 0 --burn 60 --neval 8 --tsx 0.222 --tsy 0.062 --init s$n.pkl --set alpha:4=$mu --seed 1$n$k; mu=$(newmu k${n}_$k $mu); done
    run t$n "128 64 32" --mf $n --tau ${TAU[$n]} --tsx 0.222 --tsy 0.062 --mu 1.7 --n_target 56 --mu_gain 0.011 --freeze alpha:0,c --init s$n.pkl --set alpha:4=$mu --sr_eps 0.01 --kl 0.01 --maxstep 0.05 --lr 0.1 --decay 150 --navg 30 --iters 120 --every 10 --burn 100 --neval 0 --seed 2$n; fi
  mu=$($PY -c "import pickle; print(float(pickle.load(open('t$n.pkl','rb'))['alpha'][4]))"); $PY -c "import pickle, numpy as np; p = pickle.load(open('t$n.pkl','rb')); pickle.dump(dict(p, w=np.zeros($n + 1)), open('s$((n + 1)).pkl','wb'))"
done
ev() { local n=$1 sx=$2 sy=$3 r=$4 ne=$5 T=e$1_$2_$3_$4 Q=e$1_$2_$3_$(($4 - 1)) m; [ -f $T.json ] && return; [ $(($(date +%s) - t0)) -gt $((HMAX * 3600)) ] && return
  m=$($PY -c "import pickle; print(float(pickle.load(open('t$n.pkl','rb'))['alpha'][4]))"); if [ $r = 0 ]; then for k in 1 2; do run c${n}_${sx}_${sy}_$k "128 64" --mf $n --tau ${TAU[$n]} --iters 0 --burn 60 --neval 10 --tsx=$sx --tsy=$sy --init t$n.pkl --set alpha:4=$m --seed 3$n$k; m=$(newmu c${n}_${sx}_${sy}_$k $m); done; echo $m > mu_${n}_${sx}_$sy; return; fi
  m=$(cat mu_${n}_${sx}_$sy); run $T "32 16 8" --mf $n --tau ${TAU[$n]} --iters 0 --burn 100 --neval $ne --rho_a --rho_fac --allflip --dump --tsx=$sx --tsy=$sy --init t$n.pkl --set alpha:4=$m --seed $((4000 + 100 * r + n)); }
B=("0 0" "-0.5 -0.5" "0 -0.5"); for n in 4 5 6 7; do for b in "${B[@]}"; do ev $n $b 0; done; done
for r in $(seq 1 40); do for n in 7 6 5 4; do [ $n = 4 ] && [ $r -gt 3 ] && continue; [ $n = 5 ] && [ $r -gt 6 ] && continue; for b in "${B[@]}"; do ev $n $b $r 120; done; done; [ $(($(date +%s) - t0)) -gt $((HMAX * 3600)) ] && break; done; date > pb8.done
