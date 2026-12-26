#!/bin/bash
# box, 25.12.2026: homogeneous paired state (12x12, Xu point), tau 0.35 (tr35, effective time 0.42), stiffness with two response factors (field early / late in the projection, --rho_fac2):
# how much of the soft response is still missing with one factor? 4x4 (exact 0.0588, tau 0.25): one factor 0.075(1), two factors 0.068(3). Rounds over the three boundaries; evaluation: fac2_ana.py -w.
# Reading fixed beforehand: two factors within 0.003 of one factor (0.058): little response missing, a longer projection would not change much; clearly lower: the difference is roughly what is missing.
cd ~/tmp/facn; export XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_MEM_FRACTION=0.95 VAFQMC_QR=2 JAX_PLATFORMS=cuda; PY=${PY:-python}; t0=$(date +%s); t=35
for r in $(seq 1 9); do for b in "0 0 e35_0_0_2 0" "-0.5 -0.5 e35_-0.5_-0.5_1 0" "0 -0.5 e35_0_-0.5_1 0"; do set -- $b; T=z${t}_$1_$2_$r; Q=z${t}_$1_$2_$((r - 1)); [ -f $Q.json ] || Q=$3; [ -f $T.json ] && continue
  [ $(($(date +%s) - t0)) -gt $((${HMAX:-8} * 3600)) ] && break 2
  mu=$($PY -c "import json,pickle; j=json.load(open('$Q.json')); print(round(float(pickle.load(open('$Q.pkl','rb'))['alpha'][4]) + max(-.8, min(.8, (126 - j['N']) / 6.4)), 4))")
  for ch in 4 2 1; do echo "$T mu $mu chunk $ch $(date +%d.%H:%M)" >> facn.log
    $PY -u vafqmc_par.py 12 12 63 63 8.0 --tp -0.2 --nambu --mf 4 --f32 --ndev 1 --chains 512 --nsub 4 --tau 0.$t --iters 0 --burn 50 --neval 40 --rho_a --rho_fac2 --phase 0.25 --dump --init tr$t.pkl \
      --set alpha:4=$mu --chunk $ch --tsx=$1 --tsy=$2 --seed $((9000 + 10 * r + ${#1} + ${#2})) $T > $T.out 2>&1 < /dev/null; [ -f $T.json ] && break; mv $T.out $T.failed$ch.txt; done
done; done; date > fac2.done
