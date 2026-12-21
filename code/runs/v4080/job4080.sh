#!/bin/bash
# 18.12.2026 vast RTX 4080 SUPER 16 GB (ssh9.vast.ai:30697, 300/320 W): 16x16 t'=0 PBC 112+112 U=8 HOMOGENEOUS AF start (no --stripe),
# comparison to our stripe P=16 -194.056(24) and Sorella (stripe-uniform < 0.001t/site, but his uniform = d-wave BCS, ours = AF without pairing).
# 300 it, fused gradient, chunk 64 (fallback 32). Then job4080.done -> pull -> destroy.
cd /workspace/ahm
while [ ! -f setup.done ]; do [ -f setup.failed ] && exit 1; sleep 20; done
source env.sh
for v in CONTAINER_ID CONTAINER_API_KEY; do
  [ -z "${!v}" ] && export $v="$(tr '\0' '\n' < /proc/1/environ | sed -n "s/^$v=//p")"; done
vastai show instance $CONTAINER_ID --api-key $CONTAINER_API_KEY --raw > proxy.txt 2>/dev/null
export JAX_PLATFORMS=cuda XLA_PYTHON_CLIENT_PREALLOCATE=false VAFQMC_QR=2
vr() { local tag=$1; shift; [ -f $tag.json ] && return; echo "$tag $(date -u)" >> job.log; python -u vafqmc_par.py "$@" $tag > $tag.out 2>&1; }
G="16 16 112 112 8.0 --af 0.1 --af0 0.3 --f32 --chains 2048 --nsub 4 --nsub_max 8 --sr_eps 0.01 --kl 0.01 --kl_decay --maxstep 1 --ndev 1 --mf 4 --tau 0.5 --burn 200 --neval 320 --every 10 --lr 0.3 --decay 150 --navg 50 --iters 300 --seed 181 --corr"
vr v1616_hom $G --chunk 64
[ -f v1616_hom.json ] || { mv v1616_hom.out v1616_hom_c64fail.out; vr v1616_hom $G --chunk 32; }
echo "done $(date -u)" >> job.log; date > job4080.done
for i in $(seq 1 180); do [ -f pulled ] && break; sleep 60; done
K=""; [ -n "$CONTAINER_API_KEY" ] && K="--api-key $CONTAINER_API_KEY"
if [ -f pulled ]; then echo y | vastai destroy instance $CONTAINER_ID $K; else echo y | vastai stop instance $CONTAINER_ID $K; fi
