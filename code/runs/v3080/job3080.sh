#!/bin/bash
# 17.12.2026 vast RTX 3080 Ti (190.136.162.61:50063), sequential:
# (1) NQS 8x6 Hg APBC-x+y 20+20 (closed shell 0.217): cold start A=0, then twist A=0.05 x with current -> E, rho vs VAFQMC (box s86_*)
# (2) VAFQMC 16x8 Hg APBC-y 54+54 (NQS fh168_A0 -107.4326(115)): homogeneous vs stripe P=8 in x (lambda 4, rho_l 0.625), then twist A=0.05 for both
# job3080.done; then wait <= 3 h for 'pulled' -> destroy (else stop).
cd /workspace/ahm
while [ ! -f setup.done ]; do [ -f setup.failed ] && exit 1; sleep 20; done
source env.sh
for v in CONTAINER_ID CONTAINER_API_KEY; do
  [ -z "${!v}" ] && export $v="$(tr '\0' '\n' < /proc/1/environ | sed -n "s/^$v=//p")"; done
vastai show instance $CONTAINER_ID --api-key $CONTAINER_API_KEY --raw > proxy.txt 2>/dev/null
PI=3.141592653589793
B="--tp -0.19 --tpp 0.18 --cy --dw 0.8 --d 32 --layers 4 --heads 4 --phx $PI --phy $PI"
run() { local tag=$1 ch=$2 R="" c; shift 2; [ -f $tag.ckpt ] && R="--resume"; local -a CHS; IFS='|' read -ra CHS <<< "$ch"
  for c in "${CHS[@]}"; do
    [ -f $tag.json ] && break
    echo "$tag: $c $(date -u)" >> job.log
    python -u "$@" $c $R >> $tag.out 2>&1; R="--resume"; done; }
CT="--chunk 128 --chunkbwd 512|--chunk 64 --chunkbwd 256|--chunk 32 --chunkbwd 128|--chunk 16 --chunkbwd 64"
M="--ns 2048 --chains 1024 --every 25 --current --dir x --neval 65536 --evalpart 16384"
run n86_A0 "$CT" nqs_sbp.py 8 6 20 20 8 0 n86_A0 $B $M --iters 600 --decay 200
[ -f n86_A0.mpack ] && run n86_x0.05 "$CT" nqs_sbp.py 8 6 20 20 8 0.05 n86_x0.05 $B $M --init n86_A0.mpack --iters 200 --decay 100
# VAFQMC (float32 propagation + CholeskyQR every 2 layers; matmul precision highest from env.sh)
export JAX_PLATFORMS=cuda XLA_PYTHON_CLIENT_PREALLOCATE=false VAFQMC_QR=2
O="16 8 54 54 8.0 --tp -0.19 --tpp 0.18 --apbcy --af 0.1 --af0 0.3 --f32 --chains 2048 --chunk 256 --nsub 4 --sr_eps 0.01 --kl 0.01 --maxstep 1 --ndev 1 --mf 4 --tau 0.5 --burn 200 --neval 320 --every 10"
vr() { local tag=$1; shift; [ -f $tag.json ] && return; echo "$tag $(date -u)" >> job.log; python -u vafqmc_par.py "$@" $tag > $tag.out 2>&1; }
vr v168_hom  $O --lr 0.3 --decay 150 --navg 50 --iters 300 --seed 91 --corr
vr v168_st8x $O --lr 0.3 --decay 150 --navg 50 --iters 300 --seed 92 --corr --stripe 8 --stripe_dir x
[ -f v168_hom.pkl ]  && vr v168x_hom  $O --A 0.05 --init v168_hom.pkl  --lr 0.1 --decay 50 --navg 30 --iters 100 --seed 93
[ -f v168_st8x.pkl ] && vr v168x_st8x $O --A 0.05 --init v168_st8x.pkl --lr 0.1 --decay 50 --navg 30 --iters 100 --seed 94 --stripe 8 --stripe_dir x
echo "done $(date -u)" >> job.log; date > job3080.done
for i in $(seq 1 180); do [ -f pulled ] && break; sleep 60; done
K=""; [ -n "$CONTAINER_API_KEY" ] && K="--api-key $CONTAINER_API_KEY"
if [ -f pulled ]; then echo y | vastai destroy instance $CONTAINER_ID $K; else echo y | vastai stop instance $CONTAINER_ID $K; fi
