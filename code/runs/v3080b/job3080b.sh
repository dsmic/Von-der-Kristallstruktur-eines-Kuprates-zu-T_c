#!/bin/bash
# 17.12.2026 vast RTX 3080 20 GB (ssh1.vast.ai:16049, 210 W limit, gpubench 17-21 TFLOPS) after the 3090 was lost:
# (1) eval-only of the 16x8 y-twist (v168ya_hom parameters it 100, adiabatic phi) -> rho_y
# (2) 16x16 t'=0 PBC 112+112 U=8 stripe P=16 (varbench Sorella -194.215(7), NQS g1616 -192.072(23)), fused gradient, 300 it
# (3) energy variance 16x8 if time. Then job3080b.done -> pull -> destroy.
cd /workspace/ahm
while [ ! -f setup.done ]; do [ -f setup.failed ] && exit 1; sleep 20; done
source env.sh
for v in CONTAINER_ID CONTAINER_API_KEY; do
  [ -z "${!v}" ] && export $v="$(tr '\0' '\n' < /proc/1/environ | sed -n "s/^$v=//p")"; done
vastai show instance $CONTAINER_ID --api-key $CONTAINER_API_KEY --raw > proxy.txt 2>/dev/null
export JAX_PLATFORMS=cuda XLA_PYTHON_CLIENT_PREALLOCATE=false VAFQMC_QR=2
vr() { local tag=$1; shift; [ -f $tag.json ] && return; echo "$tag $(date -u)" >> job.log; python -u vafqmc_par.py "$@" $tag > $tag.out 2>&1; }
O="16 8 54 54 8.0 --tp -0.19 --tpp 0.18 --apbcy --af 0.1 --af0 0.3 --f32 --chains 2048 --chunk 128 --nsub 4 --ndev 1 --mf 4 --tau 0.5 --burn 200 --neval 320 --every 10"
vr v168ya_ev $O --A 0.05 --twist_dir y --init v168ya_hom.pkl --iters 0 --seed 98
G="16 16 112 112 8.0 --stripe 16 --stripe_dir x --af 0.1 --f32 --chains 2048 --nsub 4 --nsub_max 8 --sr_eps 0.01 --kl 0.01 --kl_decay --maxstep 1 --ndev 1 --mf 4 --tau 0.5 --burn 200 --neval 320 --every 10 --lr 0.3 --decay 150 --navg 50 --iters 300 --seed 161 --corr"
vr v1616_st16 $G --chunk 128
[ -f v1616_st16.json ] || { mv v1616_st16.out v1616_st16_c128fail.out; vr v1616_st16 $G --chunk 32; }
vr v168h2_hom $O --init v168_hom.pkl --iters 0 --seed 96 --h2
echo "done $(date -u)" >> job.log; date > job3080b.done
for i in $(seq 1 180); do [ -f pulled ] && break; sleep 60; done
K=""; [ -n "$CONTAINER_API_KEY" ] && K="--api-key $CONTAINER_API_KEY"
if [ -f pulled ]; then echo y | vastai destroy instance $CONTAINER_ID $K; else echo y | vastai stop instance $CONTAINER_ID $K; fi
