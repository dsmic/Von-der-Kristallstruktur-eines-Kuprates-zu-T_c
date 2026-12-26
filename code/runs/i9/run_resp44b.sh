#!/bin/bash
# 25.12.2026 (i9): field_response.py on 4x4 (Xu and Hg, tau 0.25) with many samples: one factor against early / late factors and all steps separately, exact 0.0588 / 0.1999.
cd "$(dirname "$0")/../.."; export JAX_PLATFORMS=cpu; O=../data/nqs/resp44; while [ -n "$1" ] && kill -0 $1 2>/dev/null; do sleep 10; done
one() { taskset -c $(($1 * 12))-$(($1 * 12 + 11)) nice ${PY:-python} -u field_response.py 4 4 7 7 8 $3 $4 3 0.25 ../data/nqs/i9_hg44/v$2_t0.25.pkl $O/$2_t0.25_long.npz ${NB:-4500} 256 > $O/$2_t0.25_long.out 2>&1; }
one 0 xu -0.2 0.0 & one 1 hg -0.19 0.18 & wait
