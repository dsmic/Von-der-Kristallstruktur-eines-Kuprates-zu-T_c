#!/bin/bash
# vast RTX 3060 (v3060e), 25.12.2026: Wang's two parameter sets on 12x12 (stiffness with one factor), second attempt. The first training of t' = 0 started from the Xu state with 110 instead of 126 electrons: the
# regulation of mu ran away (1.7 -> 3.5) and the ansatz learned a t'. Now: mu0 of the BCS state moved for the new hoppings (iwa2, iwb2), propagator mu (alpha:4) calibrated to <N> = 126 +- 1.5 before the training.
cd /workspace/ahm; rm -f pulled; source env.sh; export XLA_PYTHON_CLIENT_PREALLOCATE=false VAFQMC_QR=2 JAX_PLATFORMS=cuda; PY=${PY:-python}; C="12 12 63 63 8.0 --nambu --mf 4 --tau 0.35 --f32 --ndev 1 --chains 512 --nsub 4"
r() { local N=$1 cs=$2; shift 2; [ -f $N.json ] && return; for ch in $cs; do echo "$N chunk $ch $(date +%d.%H:%M)" >> wang.log; $PY -u vafqmc_par.py $C "$@" --chunk $ch $N > $N.out 2>&1 < /dev/null; [ -f $N.json ] && break; mv $N.out $N.failed$ch.txt; done; }
next_mu() { $PY -c "import json; n = json.load(open('$1.json'))['N']; print(round($2 + max(-2.5, min(2.5, (126 - n) / 6.4)), 4), int(abs(n - 126) < 1.5), n)"; }
declare -A H=([wa]="--tp 0.0 --tpp 0.0" [wb]="--tp -0.3 --tpp 0.2")
for s in wa wb; do [ -f t_$s.json ] || { mu=$($PY -c "import pickle; print(float(pickle.load(open('i${s}2.pkl','rb'))['alpha'][4]))")
    for k in 1 2 3 4; do r k_${s}_$k "32 16" ${H[$s]} --iters 0 --burn 40 --neval 8 --tsx 0.222 --tsy 0.062 --init i${s}2.pkl --set alpha:4=$mu --seed 70$k; set -- $(next_mu k_${s}_$k $mu); echo "$s start $k: mu $mu N $3" >> wang.log; [ $2 = 1 ] && break; mu=$1; done
    [ $2 = 1 ] || { echo "$s: no start with 126 electrons, skipped" >> wang.log; continue; }; }
  r t_$s "32 16 8" ${H[$s]} --tsx 0.222 --tsy 0.062 --mu 1.7 --n_target 126 --mu_gain 0.005 --freeze alpha:0,c --init i${s}2.pkl --set alpha:4=$mu --sr_eps 0.01 --kl 0.01 --maxstep 0.05 --lr 0.1 --decay 150 --navg 20 --iters 80 --every 10 --burn 60 --neval 0 --seed 71
  for b in "0 0" "-0.5 -0.5" "0 -0.5"; do set -- $b; r c_${s}_$1_$2 "16 8" ${H[$s]} --iters 0 --burn 40 --neval 12 --tsx=$1 --tsy=$2 --init t_$s.pkl --seed 72
    m=$($PY -c "import json,pickle; j=json.load(open('c_${s}_$1_$2.json')); print(round(float(pickle.load(open('t_$s.pkl','rb'))['alpha'][4]) + max(-1.5, min(1.5, (126 - j['N']) / 6.4)), 4))"); echo "$s $1 $2: propagator mu $m" >> wang.log
    r e_${s}_$1_$2_1 "8 4 2" ${H[$s]} --iters 0 --burn 50 --neval 60 --rho_a --rho_fac --phase 0.25 --dump --tsx=$1 --tsy=$2 --init t_$s.pkl --set alpha:4=$m --seed 73; done; done; date > wang.done
