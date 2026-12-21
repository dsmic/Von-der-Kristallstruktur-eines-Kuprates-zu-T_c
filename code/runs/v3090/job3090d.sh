#!/bin/bash
# takes over from job3090c.sh (killed while v168xa_hom was running): finish 16x8 (twist y adiabatic, variance), then
# 16x16 t'=0 PBC 112+112 U=8 (varbench square_256_P_112_8: Sorella VAFQMC stripe -194.215(7); our NQS g1616 -192.072(23)):
# stripe ansatz P=16 (lambda 8, filled), tau 0.5 n 4, SR 300 it with --kl_decay and sign-adaptive batches (pkl every 10 it = checkpoint).
# Then job3090d.done -> pull -> destroy.
cd /workspace/ahm; source env.sh
for v in CONTAINER_ID CONTAINER_API_KEY; do
  [ -z "${!v}" ] && export $v="$(tr '\0' '\n' < /proc/1/environ | sed -n "s/^$v=//p")"; done
export JAX_PLATFORMS=cuda XLA_PYTHON_CLIENT_PREALLOCATE=false VAFQMC_QR=2
while pgrep -f "vafqmc_par.py.*v168xa_hom$" > /dev/null; do sleep 60; done
O="16 8 54 54 8.0 --tp -0.19 --tpp 0.18 --apbcy --af 0.1 --af0 0.3 --f32 --chains 2048 --chunk 256 --nsub 4 --sr_eps 0.01 --kl 0.01 --maxstep 1 --ndev 1 --mf 4 --tau 0.5 --burn 200 --neval 320 --every 10"
vr() { local tag=$1; shift; [ -f $tag.json ] && return; echo "$tag $(date -u)" >> job.log; python -u vafqmc_par.py "$@" $tag > $tag.out 2>&1; }
TW="--A 0.05 --lr 0.1 --decay 50 --navg 30 --iters 100"
vr v168ya_hom $O $TW --init v168_hom.pkl --seed 95 --twist_dir y
vr v168h2_hom $O --init v168_hom.pkl --iters 0 --seed 96 --h2
# 16x16 t'=0 PBC: chunk 64 (memory ~4x per sample vs 16x8); fallback chunk 32 if it crashes
G="16 16 112 112 8.0 --stripe 16 --stripe_dir x --af 0.1 --f32 --chains 2048 --nsub 4 --nsub_max 8 --sr_eps 0.01 --kl 0.01 --kl_decay --maxstep 1 --ndev 1 --mf 4 --tau 0.5 --burn 200 --neval 320 --every 10 --lr 0.3 --decay 150 --navg 50 --iters 300 --seed 161 --corr"
vr v1616_st16 $G --chunk 64
[ -f v1616_st16.json ] || { mv v1616_st16.out v1616_st16_c64fail.out; vr v1616_st16 $G --chunk 32; }
echo "done d $(date -u)" >> job.log; date > job3090d.done
for i in $(seq 1 180); do [ -f pulled ] && break; sleep 60; done
K=""; [ -n "$CONTAINER_API_KEY" ] && K="--api-key $CONTAINER_API_KEY"
if [ -f pulled ]; then echo y | vastai destroy instance $CONTAINER_ID $K; else echo y | vastai stop instance $CONTAINER_ID $K; fi
