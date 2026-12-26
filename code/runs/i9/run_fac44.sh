#!/bin/bash
# 24.12.2026 (i9): best response factor on 4x4 at tau 1.0 with many samples (field_response.py: outliers, Xu 0.058(20)); --flipavg. Two jobs in parallel, rounds until the file STOP exists.
cd "$(dirname "$0")/../.."; export JAX_PLATFORMS=cpu XLA_FLAGS=--xla_force_host_platform_device_count=12 VAFQMC_QR=2; O=../data/nqs/resp44; D=../data/nqs/i9_hg44
one() { for k in $(seq 1 ${NK:-4}); do [ -f $O/STOP ] && break; T=$O/fac_$2_t1.0_$k; [ -f $T.json ] || taskset -c $(($1 * 12))-$(($1 * 12 + 11)) nice ${PY:-python} -u vafqmc_par.py 4 4 7 7 8.0 --tp $3 --tpp $4 --mf 6 --tau 1.0 --chains 384 --chunk 32 --iters 0 --burn 100 --neval ${NE:-1500} --rho_a --rho_fac --flipavg --init $D/v$2_t1.0.pkl --seed 7$k $T > $T.out 2>&1; done; }
one 0 xu -0.2 0.0 & one 1 hg -0.19 0.18 & wait
