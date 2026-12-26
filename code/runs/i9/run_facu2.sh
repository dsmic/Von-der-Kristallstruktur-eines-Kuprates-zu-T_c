#!/bin/bash
# 25.12.2026 (i9): two response factors for the unpaired 12x12 states (tau 0.27, as xus_*, hs_*): is the small effect on the paired state (-0.0003(4), 4x4 unpaired: -0.0078(9)) due to the pairing?
cd "$(dirname "$0")/../.."; O=../data/nqs/i9_facu; export JAX_PLATFORMS=cpu XLA_FLAGS=--xla_force_host_platform_device_count=16 VAFQMC_QR=2; t0=$(date +%s)
for k in $(seq 1 12); do for v in "xu -0.2 0.0 v3060d/run/tx0375"; do set -- $v; T=$O/two_$1_$k; [ -f $T.json ] && continue; [ $(($(date +%s) - t0)) -gt $((${HMAX:-10} * 3600)) ] && break 2
  echo "two_$1_$k $(date +%d.%H:%M)" >> $O/facu.log; nice ${PY:-python} -u vafqmc_par.py 12 12 63 63 8.0 --tp $2 --tpp $3 --mf 4 --tau 0.27 --f32 --chains 512 --chunk 8 --nsub 4 --iters 0 --burn 60 --neval 60 --rho_a --rho_fac2 --allflip \
    --init ../data/nqs/$4.pkl --seed 97$k $T > $T.out 2>&1; done; done
