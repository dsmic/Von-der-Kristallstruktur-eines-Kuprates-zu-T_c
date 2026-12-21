#!/bin/bash
# 17.12.2026 takeover of job3080b.sh (killed by PID while python v1616_st16 (PID 3346) keeps running):
# after 16x16: twist A=0.025 in x and y (stripe state, adiabatic overlap >= 0.997 checked on the i9), 100 it from v1616_st16 + eval
# -> rho_x, rho_y on 16x16 t'=0; then 16x8 energy variance. Then job3080c.done -> pull -> destroy.
cd /workspace/ahm
source env.sh
for v in CONTAINER_ID CONTAINER_API_KEY; do
  [ -z "${!v}" ] && export $v="$(tr '\0' '\n' < /proc/1/environ | sed -n "s/^$v=//p")"; done
export JAX_PLATFORMS=cuda XLA_PYTHON_CLIENT_PREALLOCATE=false VAFQMC_QR=2
vr() { local tag=$1; shift; [ -f $tag.json ] && return; echo "$tag $(date -u)" >> job.log; python -u vafqmc_par.py "$@" $tag > $tag.out 2>&1; }
while kill -0 3346 2>/dev/null; do sleep 30; done
O="16 8 54 54 8.0 --tp -0.19 --tpp 0.18 --apbcy --af 0.1 --af0 0.3 --f32 --chains 2048 --chunk 128 --nsub 4 --ndev 1 --mf 4 --tau 0.5 --burn 200 --neval 320 --every 10"
G="16 16 112 112 8.0 --stripe 16 --stripe_dir x --af 0.1 --f32 --chains 2048 --nsub 4 --nsub_max 8 --sr_eps 0.01 --kl 0.01 --kl_decay --maxstep 1 --ndev 1 --mf 4 --tau 0.5 --burn 200 --neval 320 --every 10 --lr 0.3 --decay 150 --navg 50 --iters 300 --seed 161 --corr"
[ -f v1616_st16.json ] || { mv v1616_st16.out v1616_st16_c128fail.out; vr v1616_st16 $G --chunk 32; }
T="16 16 112 112 8.0 --stripe 16 --stripe_dir x --af 0.1 --f32 --chains 2048 --chunk 128 --nsub 4 --nsub_max 8 --sr_eps 0.01 --kl 0.01 --maxstep 1 --ndev 1 --mf 4 --tau 0.5 --burn 200 --neval 320 --every 10 --A 0.025 --lr 0.1 --decay 50 --navg 30 --iters 100 --init v1616_st16.pkl"
if [ -f v1616_st16.json ]; then
  vr v1616xa $T --twist_dir x --seed 163
  vr v1616ya $T --twist_dir y --seed 165
fi
vr v168h2_hom $O --init v168_hom.pkl --iters 0 --seed 96 --h2
echo "done c $(date -u)" >> job.log; date > job3080c.done
for i in $(seq 1 180); do [ -f pulled ] && break; sleep 60; done
K=""; [ -n "$CONTAINER_API_KEY" ] && K="--api-key $CONTAINER_API_KEY"
if [ -f pulled ]; then echo y | vastai destroy instance $CONTAINER_ID $K; else echo y | vastai stop instance $CONTAINER_ID $K; fi
