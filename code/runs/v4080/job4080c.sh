#!/bin/bash
# 18.12.2026 takeover of job4080b.sh (killed by PID; python v1616xa0_ev keeps running): instead of the eval-only y twist,
# --rho_a at A=0 with the v1616_st16 parameters (rho_x and rho_y from d<J>/dA at fixed theta, real sampling) = first GPU check
# of --rho_a at 16x16; compare rho_x 0.0191 (retrained) / v1616xa0_ev (unretrained twist), rho_y 0.0174 (it-60 params).
# 2048 chains x neval 320 (655360 samples), chunk 32; fallback 1024 x 640 chunk 16. Then job4080c.done -> pull -> destroy.
cd /workspace/ahm
source env.sh
for v in CONTAINER_ID CONTAINER_API_KEY; do
  [ -z "${!v}" ] && export $v="$(tr '\0' '\n' < /proc/1/environ | sed -n "s/^$v=//p")"; done
export JAX_PLATFORMS=cuda XLA_PYTHON_CLIENT_PREALLOCATE=false VAFQMC_QR=2
vr() { local tag=$1; shift; [ -f $tag.json ] && return; echo "$tag $(date -u)" >> job.log; python -u vafqmc_par.py "$@" $tag > $tag.out 2>&1; }
while kill -0 3416 2>/dev/null; do sleep 30; done
R="16 16 112 112 8.0 --stripe 16 --stripe_dir x --af 0.1 --f32 --nsub 4 --ndev 1 --mf 4 --tau 0.5 --burn 200 --every 10 --iters 0 --init v1616_st16.pkl --rho_a --seed 193"
vr v1616_rhoa $R --chains 2048 --neval 320 --chunk 32
[ -f v1616_rhoa.json ] || { mv v1616_rhoa.out v1616_rhoa_fail1.out; vr v1616_rhoa $R --chains 1024 --neval 640 --chunk 16; }
echo "done c $(date -u)" >> job.log; date > job4080c.done
for i in $(seq 1 180); do [ -f pulled ] && break; sleep 60; done
K=""; [ -n "$CONTAINER_API_KEY" ] && K="--api-key $CONTAINER_API_KEY"
if [ -f pulled ]; then echo y | vastai destroy instance $CONTAINER_ID $K; else echo y | vastai stop instance $CONTAINER_ID $K; fi
