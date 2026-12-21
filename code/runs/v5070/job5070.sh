#!/bin/bash
# 18.12.2026 vast RTX 5070 12 GB (ssh7.vast.ai:20683, 175/300 W, 0.12 $/h): 16x16 Hg 107+107 PBC stripe starts moved from the box,
# same test format as hg1616_hom3 (512 chains x 4, fits the 48 MB L2), --phi_gap 0.03: P=16 (m0 0.8 v0 0.2), P=8 (m0 0.5 v0 0.2);
# each 300 it training + --rho_a --corr eval. Then wait up to 6 h for next.sh (must rm pulled first), else destroy (if pulled).
cd /workspace/ahm
source env.sh
for v in CONTAINER_ID CONTAINER_API_KEY; do
  [ -z "${!v}" ] && export $v="$(tr '\0' '\n' < /proc/1/environ | sed -n "s/^$v=//p")"; done
vastai show instance $CONTAINER_ID --api-key $CONTAINER_API_KEY --raw > proxy.txt 2>/dev/null
export JAX_PLATFORMS=cuda XLA_PYTHON_CLIENT_PREALLOCATE=false VAFQMC_QR=2
while pgrep -f "^python -u vafqmc_par.py.*benchit_tmp" > /dev/null; do sleep 20; done
vr() { local tag=$1; shift; [ -f $tag.json ] && return; echo "$tag $(date -u)" >> job.log; python -u vafqmc_par.py "$@" $tag > $tag.out 2>&1; }
H="16 16 107 107 8.0 --tp -0.19 --tpp 0.18 --af 0.1 --f32 --chains 512 --chunk 16 --nsub 4 --sr_eps 0.01 --kl 0.01 --maxstep 1 --ndev 1 --mf 4 --tau 0.5 --burn 200 --every 10 --phi_gap 0.03"
for S in "16 0.8 0.2" "8 0.5 0.2"; do
  set -- $S; P=$1; T=hg1616_st$P
  vr $T $H --stripe $P --stripe_dir x --stripe_m0 $2 --stripe_v0 $3 --lr 0.3 --decay 150 --kl_decay --iters 300 --navg 50 --neval 0 --seed 17$P
  [ -f $T.json ] && vr ${T}_rhoa $H --stripe $P --stripe_dir x --init $T.pkl --iters 0 --neval 320 --rho_a --corr --seed 18$P
done
echo "done $(date -u)" >> job.log; date > job5070.done
K=""; [ -n "$CONTAINER_API_KEY" ] && K="--api-key $CONTAINER_API_KEY"
n=0
while [ $n -lt 360 ]; do
  if [ -f next.sh ]; then mv next.sh next_running.sh; echo "next.sh $(date -u)" >> job.log; bash next_running.sh > next_running.log 2>&1; mv next_running.sh next_done_$(date +%s).sh; n=0; fi
  sleep 60; n=$((n+1))
done
if [ -f pulled ]; then echo y | vastai destroy instance $CONTAINER_ID $K; else echo y | vastai stop instance $CONTAINER_ID $K; fi
