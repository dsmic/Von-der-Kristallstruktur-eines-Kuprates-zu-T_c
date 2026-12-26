#!/bin/bash
# 24./25.12.2026 (i9, nice): unpaired 12x12 states at tau 0.375 with the response factor again, samples near a zero of the weight now in double precision (box_fac: rounding outliers, one Hg block
# destroyed). Hg: too noisy at tau 0.375 (hg_1: 0.08(3)), therefore the same parameters with tau 0.27 (hs_*, later also Xu: xus_*). Alternating Hg / Xu until HMAX hours have passed. Evaluation: fac_ana.py.
cd "$(dirname "$0")/../.."; O=../data/nqs/i9_facu; mkdir -p $O; PY=${PY:-python}; export JAX_PLATFORMS=cpu XLA_FLAGS=--xla_force_host_platform_device_count=16 VAFQMC_QR=2; t0=$(date +%s)
for k in 1 2 3 4 5 6; do for v in "hg -0.19 0.18 box_tau/th0375 0.27" "xu -0.2 0.0 v3060d/run/tx0375 0.27"; do set -- $v; T=$O/$1_$k; T=$O/$1s_$k; [ $1 = hg ] && T=$O/hs_$k; [ -f $T.json ] && continue; [ $(($(date +%s) - t0)) -gt $((${HMAX:-10} * 3600)) ] && break 2
  echo "$1_$k $(date +%d.%H:%M)" >> $O/facu.log; nice $PY -u vafqmc_par.py 12 12 63 63 8.0 --tp $2 --tpp $3 --mf 4 --tau $5 --f32 --chains 512 --chunk 16 --iters 0 --burn 100 --neval ${NE:-60} --rho_a --rho_fac --flipavg \
    --dump --init ../data/nqs/$4.pkl --seed 95$k $T > $T.out 2>&1; done; done; date > $O/facu.done
