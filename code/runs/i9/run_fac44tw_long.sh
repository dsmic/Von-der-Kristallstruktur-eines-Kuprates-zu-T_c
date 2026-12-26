#!/bin/bash
# 26.12.2026 (i9): as run_fac44tw.sh with the long projection (tau 1.0, 6 steps, effective about 1): does the error of the stiffness come from the short projection?
cd "$(dirname "$0")/../.."; export JAX_PLATFORMS=cpu XLA_FLAGS=--xla_force_host_platform_device_count=8 VAFQMC_QR=2; I=../data/nqs/i9_hg44
one() { read -r core s tp tpp n t x y init k <<< "$1"; T=../data/nqs/fac44tw_long/${s}_${x}_${y}_$k; [ -f $T.json ] && return
  taskset -c $((core * 8))-$((core * 8 + 7)) ${PY:-python} -u vafqmc_par.py 4 4 7 7 8.0 --tp $tp --tpp $tpp --nambu --mu 0 --mf $n --tau $t --chains 256 --nsub 4 --tsx=$x --tsy=$y --iters 0 --burn 100 --neval ${NE:-1000} \
    --rho_a --rho_fac --rho_dir x --allflip --init ../data/nqs/i9_hg44/$init.pkl --seed 9$k $T > $T.out 2>&1; }
export -f one
for k in 1 2 3; do
  printf '%s\n' "xu -0.2 0.0 6 1.0 0 0 vxu_t1.0n" "hg -0.19 0.18 6 1.0 0 0 vhg_t1.0n" "xu -0.2 0.0 6 1.0 0.222 0.062 rxu_t1.0_0.222_0.062" "xu -0.2 0.0 6 1.0 0.333 0.125 rxu_t1.0_0.333_0.125" "xu -0.2 0.0 6 1.0 0.4 0.3 rxu_t1.0_0.4_0.3" \
    "xu -0.2 0.0 6 1.0 0.15 0.35 rxu_t1.0_0.15_0.35" "hg -0.19 0.18 6 1.0 0.25 0.167 rhg_t1.0_0.25_0.167" "hg -0.19 0.18 6 1.0 0.4 0.3 rhg_t1.0_0.4_0.3" > /tmp/fac44tw.$$
  for c in 0 1 2; do awk "NR % 3 == $c" /tmp/fac44tw.$$ | while read l; do one "$c $l $k"; done & done; wait; done; rm -f /tmp/fac44tw.$$; date > ../data/nqs/fac44tw_long/done
