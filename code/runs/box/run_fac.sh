#!/bin/bash
# box, 24.12.2026: best common response factor (--rho_fac) of the unpaired 12x12 states at tau 0.375, x and y, --flipavg against outliers (real weights at the periodic boundary).
# First the 4x4 check in single precision (exact 0.0588; field_response.py in double precision: rho_a 0.0914(6), curvature 0.0791(9), best factor 0.0752(14)). Then alternating rounds.
cd ~/tmp/fac; export XLA_PYTHON_CLIENT_PREALLOCATE=false VAFQMC_QR=2 JAX_PLATFORMS=cuda; PY=${PY:-python}
r() { local T=$1; shift; [ -f $T.json ] && return; for c in 16 8 4; do echo "$T chunk $c $(date +%H:%M)" >> fac.log; $PY -u vafqmc_par.py "$@" --f32 --ndev 1 --iters 0 --rho_a --rho_fac --flipavg --chunk $c $T > $T.out 2>&1 < /dev/null; [ -f $T.json ] && break; done; }
r c44 4 4 7 7 8.0 --tp -0.2 --mf 4 --tau 0.5 --chains 512 --burn 50 --neval 100 --init vxu_t0.5.pkl --seed 3
for k in 1 2 3; do for v in "xu -0.2 0.0 tx0375" "hg -0.19 0.18 th0375"; do set -- $v
  r $1_$k 12 12 63 63 8.0 --tp $2 --tpp $3 --mf 4 --tau 0.375 --chains 512 --burn 100 --neval ${NE:-160} --init $4.pkl --seed 90$k; done; done; date > fac.done
