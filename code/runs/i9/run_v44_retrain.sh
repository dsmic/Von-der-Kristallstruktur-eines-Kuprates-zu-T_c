#!/bin/bash
# 24.12.2026 (i9): 4x4, 7+7, U 8: unpaired VAFQMC states retrained at every twist (before: parameters trained at the periodic boundary and transferred), then E and rho_x. Nambu form with
# Delta = 0; mu (gauge) and the pairing entries frozen. Exact values: data/ed/hg44, code/ref/check44.json. Three jobs in parallel.
cd "$(dirname "$0")/../.."; export JAX_PLATFORMS=cpu XLA_FLAGS=--xla_force_host_platform_device_count=8 VAFQMC_QR=2
one() { read -r core s tp tpp n t x y mu <<< "$1"; O=../data/nqs/i9_hg44; W=$O/r${s}_t${t}_${x}_$y; [ -f ${W}_ev.json ] && return
  P="taskset -c $((core * 8))-$((core * 8 + 7)) ${PY:-python} -u vafqmc_par.py 4 4 7 7 8.0 --tp $tp --tpp $tpp --nambu --mu 0 --mf $n --tau $t --chains 256 --nsub 4 --tsx=$x --tsy=$y"
  $P --iters 250 --lr 0.1 --sr_eps 0.01 --kl 0.01 --maxstep 0.05 --decay 150 --navg 60 --phi_gap 0.03 --every 50 --neval 0 --freeze alpha:4,alpha:5,alpha0:3,alpha0:4 --init $O/v${s}_t${t}n.pkl --set alpha0:3=$mu,alpha0:4=0,alpha:5=0 --seed 11 $W > $W.out 2>&1
  $P --iters 0 --burn 50 --neval 1200 --rho_a --rho_dir x --init $W.pkl --seed 12 ${W}_ev > ${W}_ev.out 2>&1; echo "$s tau $t ($x,$y): $(grep -h '^final' ${W}_ev.out | cut -c1-80) rho $(grep -h '^rho_a_x' ${W}_ev.out | sed 's/.*= //' | cut -c1-18) rejected $(grep -c rejected $W.out)"; }
export -f one
for c in 0 1 2; do set -- $(echo "0.5:4 0.25:3 1.0:6" | cut -d' ' -f$((c + 1)) | tr ':' ' '); t=$1; n=$2
  ( for s in "xu -0.2 0.0" "hg -0.19 0.18"; do set -- $s; while read x y mu g; do one "$c $1 $2 $3 $n $t $x $y $mu"; done < ../data/nqs/i9_hg44/mu_$1_$t.txt; done ) &
done; wait
