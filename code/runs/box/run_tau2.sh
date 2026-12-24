#!/bin/bash
# box, 24.12.2026, 3:25: replaces the rest of run_tau.sh (tau 0.75 and 1.0 have no sign: 12x12 Hg <s> 0.002, 8x8 Xu 0.07): Hg 12x12 at tau 0.375 and more samples at tau 0.5, 8x8 at
# tau 0.375 and more samples at 0.5; evaluations with --flipavg against outliers (real weights at the periodic boundary).
cd ~/tmp/tau; export XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_MEM_FRACTION=0.95 VAFQMC_QR=2 JAX_PLATFORMS=cuda; D=.; PY=${PY:-python}; LOG=tau.log; source ./tau_common.sh
E8="8 8 28 28 8.0 --tp -0.2 --apbcx --apbcy"; H="12 12 63 63 8.0 --tp -0.19 --tpp 0.18"
tr th0375 "$H" ih 4 0.375 250 4 8551; ev th0375 "$H --flipavg" $D/th0375.pkl 4 0.375 250 8651
[ -f th050b_ev.json ] || ev th050b "$H --flipavg" $D/th050.pkl 4 0.5 450 8652
tr t8x0375 "$E8" ix 4 0.375 250 4 8353; ev t8x0375 "$E8 --flipavg" $D/t8x0375.pkl 4 0.375 500 8453
ev t8x050b "$E8 --flipavg" $D/t8x050.pkl 4 0.5 1000 8454
date > tau.done
