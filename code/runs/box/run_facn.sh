#!/bin/bash
# box, 24.12.2026 (replaces the single run at tau 0.5: <s> 0.29, curvature error 0.05 per block): stiffness of the homogeneous paired state (12x12, Xu point) with the best response factor for three
# projection times. Pilot tau 0.35: 1.5 % negative weights, no outliers, error 0.002 after 12k samples. For every tau the parameters are retrained at the twist (0.222, 0.062) without number
# projection, with the hopping and interaction strength of the propagator fixed (alpha:0, c), so that the effective projection time stays 1.21 tau. Then --rho_fac at PBC/APBC
# ((0, -0.5) stands for both mixed boundaries), mu corrected with <N> of the previous block (126); first block at the mixed boundary: +0.6 (tau 0.35 gave <N> 122 without). Evaluation: code/fac_ana.py. No new block after HMAX hours.
cd ~/tmp/facn; export XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_MEM_FRACTION=0.95 VAFQMC_QR=2 JAX_PLATFORMS=cuda; PY=${PY:-python}; HMAX=${HMAX:-20}; t0=$(date +%s)
C="12 12 63 63 8.0 --tp -0.2 --nambu --mf 4 --f32 --ndev 1 --chains 512 --nsub 4"
run() { local T=$1 cs=$2; shift 2; [ -f $T.json ] && return; for ch in $cs; do echo "$T chunk $ch $(date +%d.%H:%M)" >> facn.log; $PY -u vafqmc_par.py "$@" --chunk $ch $T > $T.out 2>&1 < /dev/null; [ -f $T.json ] && break; mv $T.out $T.failed$ch.txt; done; }
ev() { local t=$1 sx=$2 sy=$3 r=$4 ne=$5 T=e$1_$2_$3_$4 Q=e$1_$2_$3_$(($4 - 1)) mu; [ -f $T.json ] || [ ! -f tr$t.json ] && return; [ $(($(date +%s) - t0)) -gt $((HMAX * 3600)) ] && return
  mu=$($PY -c "import json,pickle,os; q=os.path.exists('$Q.json'); p=pickle.load(open(('$Q' if q else 'tr$t')+'.pkl','rb')); j=json.load(open('$Q.json')) if q else {'N':126,'dN':0}; print(round(float(p['alpha'][4]) + (max(-.8, min(.8, (126 - j['N']) / 6.4)) if q and j['dN'] < 0.3 else (0.6 if not q and '$sx' != '$sy' else 0)), 4))")
  run $T "8 4 2" $C --tau 0.$t --iters 0 --burn 50 --neval $ne --rho_a --rho_fac --phase 0.25 --dump --init tr$t.pkl --set alpha:4=$mu --tsx=$sx --tsy=$sy --seed $((7000 + 100 * r + t)); }
i=0; for t in 35 42 46; do m=(-3.45 -3.3 -3.2); run tr$t "32 16 8" $C --tau 0.$t --tsx 0.222 --tsy 0.062 --mu 1.7 --n_target 126 --mu_gain 0.005 --freeze alpha:0,c --init xb.pkl --set alpha:4=${m[$i]} --sr_eps 0.01 --kl 0.01 --maxstep 0.05 \
    --lr 0.1 --decay 150 --navg 20 --iters 60 --every 10 --burn 60 --neval 0 --seed 81$t; i=$((i + 1)); for b in "0 0" "-0.5 -0.5" "0 -0.5"; do ev $t $b 1 30; done; done
for r in 2 3 4 5 6 7 8; do for t in 46 42 35; do [ $t = 35 ] && [ $r -gt 3 ] && continue; for b in "0 0" "-0.5 -0.5" "0 -0.5"; do ev $t $b $r 70; done; done; done; date > facn.done
