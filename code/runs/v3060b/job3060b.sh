#!/bin/bash
# 18.12.2026 vast RTX 3060 12 GB (ssh3.vast.ai:25763, 130/190 W, "second box"): 16x16 Hg 107+107 PBC homogeneous, OTHER phi branch:
# hg1616_hom.pkl with alpha0 -> (-0.1962, 0.1874, 0.25) (the crossing hit by hg1616_hom2 at D0 ~0.287; at D0 0.25 ~4 orbitals of a shell
# are occupied differently, subspace overlap 102.7/107, gap 0.044). Same test format as box hg1616_hom3: 240 it, --phi_gap 0.03, then --rho_a --corr.
# Afterwards: wait up to 6 h for next.sh (run it, repeat); otherwise destroy (needs 'pulled' = local md5 sync ok). next.sh must rm pulled first (new results not yet synced).
cd /workspace/ahm
while [ ! -f setup.done ]; do [ -f setup.failed ] && exit 1; sleep 20; done
source env.sh
for v in CONTAINER_ID CONTAINER_API_KEY; do
  [ -z "${!v}" ] && export $v="$(tr '\0' '\n' < /proc/1/environ | sed -n "s/^$v=//p")"; done
vastai show instance $CONTAINER_ID --api-key $CONTAINER_API_KEY --raw > proxy.txt 2>/dev/null
export JAX_PLATFORMS=cuda XLA_PYTHON_CLIENT_PREALLOCATE=false VAFQMC_QR=2
vr() { local tag=$1; shift; [ -f $tag.json ] && return; echo "$tag $(date -u)" >> job.log; python -u vafqmc_par.py "$@" $tag > $tag.out 2>&1; }
H="16 16 107 107 8.0 --tp -0.19 --tpp 0.18 --af 0.1 --af0 0.3 --f32 --chains 512 --chunk 16 --nsub 4 --sr_eps 0.01 --kl 0.01 --maxstep 1 --ndev 1 --mf 4 --tau 0.5 --burn 200 --every 10 --phi_gap 0.03"
vr hg1616_D25 $H --init hg1616_D25start.pkl --lr 0.2 --decay 150 --kl_decay --iters 240 --navg 50 --neval 0 --seed 177
[ -f hg1616_D25.json ] && vr hg1616_D25_rhoa $H --init hg1616_D25.pkl --iters 0 --neval 320 --rho_a --corr --seed 178
echo "done $(date -u)" >> job.log; date > job3060b.done
K=""; [ -n "$CONTAINER_API_KEY" ] && K="--api-key $CONTAINER_API_KEY"
n=0
while [ $n -lt 360 ]; do
  if [ -f next.sh ]; then mv next.sh next_running.sh; echo "next.sh $(date -u)" >> job.log; bash next_running.sh > next_running.log 2>&1; mv next_running.sh next_done_$(date +%s).sh; n=0; fi
  sleep 60; n=$((n+1))
done
if [ -f pulled ]; then echo y | vastai destroy instance $CONTAINER_ID $K; else echo y | vastai stop instance $CONTAINER_ID $K; fi
