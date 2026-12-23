#!/bin/bash
# 23.12.2026: stiffness of the paired state (xb, 12x12 parameters) WITHOUT number projection at the four PBC/APBC points, current along y, q = 2pi/24.
# Usage: gc_rho.sh LY ROUNDS SEED   (24x6: check against the 12 projected blocks, box; 24x8: second method next to the projected blocks, vast no. 2)
# The propagator mu starts at the centred value of the projected runs + 0.062 (12x12: gives <N> = N0) and is corrected with <N> of the previous round
# (d<N>/dmu ~ Var N ~ 6.4 on 144 sites, scaled with the sites; not from a block with an outlier, dN > 0.2). Files gr_24xLY_sx_sy_round; analysis: code/elong_ana.py LY. PY / DRV: python and driver.
LY=$1; R=$2; s=$3; N0=$((LY * 21)); H=$((N0 / 2)); PY=${PY:-python}; DRV=${DRV:-vafqmc_par.py}
declare -A M; if [ $LY = 6 ]; then M=(["0 0"]=-2.847 ["-0.5 0"]=-2.956 ["0 -0.5"]=-3.280 ["-0.5 -0.5"]=-3.090); else M=(["0 0"]=-2.984 ["-0.5 0"]=-2.888 ["0 -0.5"]=-3.049 ["-0.5 -0.5"]=-3.069); fi
C="24 $LY $H $H 8.0 --tp -0.2 --nambu --mf 4 --tau 0.5 --f32 --ndev 1 --chains 512 --nsub 4 --iters 0 --burn 100 --neval 120 --rho_a --rho_q 1 --rho_dir y --init xb.pkl"
for r in $(seq $R); do for j in "0 0" "-0.5 -0.5" "-0.5 0" "0 -0.5"; do
  set -- $j; T=gr_24x${LY}_$1_$2_$r; Q=gr_24x${LY}_$1_$2_$((r-1)); s=$((s+1)); [ -f $T.json ] && continue
  mu=${M["$j"]}; [ -f $Q.json ] && mu=$($PY -c "import json,pickle; print(round(float(pickle.load(open('$Q.pkl','rb'))['alpha'][4]) + (lambda j: ($N0 - j['N']) / (6.4 * $LY / 6) if j['dN'] < 0.2 else 0)(json.load(open('$Q.json'))), 4))")
  for ch in ${CHUNKS:-8 4 2}; do echo "$T mu $mu chunk $ch $(date -u)" >> gc.log; $PY -u $DRV $C --set alpha:4=$mu --chunk $ch --tsx=$1 --tsy=$2 --seed $s $T > $T.out 2>&1; [ -f $T.json ] && break; mv $T.out $T.failed$ch.txt; done
done; done
date > gc_$LY.done
