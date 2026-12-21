#!/bin/bash
# takes over from job3090.sh (killed while v168_hom was running; NQS n86 done). 16x8 Hg APBC-y 54+54 VAFQMC "everything":
# stripe A=0, twists x and y (rho_x, rho_y), energy variance of the homogeneous state; then job3090b.done, wait <= 3 h for 'pulled' -> destroy.
cd /workspace/ahm; source env.sh
for v in CONTAINER_ID CONTAINER_API_KEY; do
  [ -z "${!v}" ] && export $v="$(tr '\0' '\n' < /proc/1/environ | sed -n "s/^$v=//p")"; done
export JAX_PLATFORMS=cuda XLA_PYTHON_CLIENT_PREALLOCATE=false VAFQMC_QR=2
while pgrep -f "vafqmc_par.py.*v168_hom$" > /dev/null; do sleep 60; done
O="16 8 54 54 8.0 --tp -0.19 --tpp 0.18 --apbcy --af 0.1 --af0 0.3 --f32 --chains 2048 --chunk 256 --nsub 4 --sr_eps 0.01 --kl 0.01 --maxstep 1 --ndev 1 --mf 4 --tau 0.5 --burn 200 --neval 320 --every 10"
vr() { local tag=$1; shift; [ -f $tag.json ] && return; echo "$tag $(date -u)" >> job.log; python -u vafqmc_par.py "$@" $tag > $tag.out 2>&1; }
ST="--stripe 8 --stripe_dir x"
vr v168_st8x $O --lr 0.3 --decay 150 --navg 50 --iters 300 --seed 92 --corr $ST
TW="--A 0.05 --lr 0.1 --decay 50 --navg 30 --iters 100"
[ -f v168_hom.pkl ]  && vr v168x_hom  $O $TW --init v168_hom.pkl --seed 93
[ -f v168_hom.pkl ]  && vr v168y_hom  $O $TW --init v168_hom.pkl --seed 95 --twist_dir y
[ -f v168_st8x.pkl ] && vr v168x_st8x $O $TW --init v168_st8x.pkl --seed 94 $ST
[ -f v168_hom.pkl ]  && vr v168h2_hom $O --init v168_hom.pkl --iters 0 --seed 96 --h2
[ -f v168_st8x.pkl ] && vr v168y_st8x $O $TW --init v168_st8x.pkl --seed 97 $ST --twist_dir y
echo "done b $(date -u)" >> job.log; date > job3090b.done
for i in $(seq 1 180); do [ -f pulled ] && break; sleep 60; done
K=""; [ -n "$CONTAINER_API_KEY" ] && K="--api-key $CONTAINER_API_KEY"
if [ -f pulled ]; then echo y | vastai destroy instance $CONTAINER_ID $K; else echo y | vastai stop instance $CONTAINER_ID $K; fi
