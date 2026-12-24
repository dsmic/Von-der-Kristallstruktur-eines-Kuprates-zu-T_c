#!/bin/bash
# 23.12.2026 (i9): exact stiffness of 4x4, 7+7, U 8 at general base twists (ts = theta / 2 pi), rho_x = [E(A0+d) - 2 E(A0) + E(A0-d)] / (4 N d^2), d = 0.05 (theta_x +- 0.2).
# Xu hoppings (t' -0.2) at four twists, Hg hoppings (t' -0.19, t'' 0.18) at two; closed shells. Six runs in parallel. Results: data/ed/hg44/tw_*.json
cd "$(dirname "$0")/../../.."; O=data/ed/hg44; mkdir -p $O
one() { read -r s tp tpp tx ty k <<< "$1"; O=data/ed/hg44; T=$O/tw_${s}_${tx}_${ty}_$k; [ -s $T.json ] && return
  read -r px py <<< "$(python3 -c "import math; print(2*math.pi*$tx + 0.2*($k), 2*math.pi*$ty)")"
  OMP_NUM_THREADS=2 python3 code/ed_lanczos_tt.py 4 4 7 7 8 $tp $tpp $px $py > $T.json 2> $T.log; }
export -f one
for t in "xu -0.2 0 0.222 0.062" "xu -0.2 0 0.333 0.125" "hg -0.19 0.18 0.25 0.167" "xu -0.2 0 0.4 0.3" "xu -0.2 0 0.15 0.35" "hg -0.19 0.18 0.4 0.3"; do for k in 0 1 -1; do echo "$t $k"; done; done | xargs -d '\n' -P 6 -I{} bash -c 'one "$1"' _ {}
date > $O/tw.done
