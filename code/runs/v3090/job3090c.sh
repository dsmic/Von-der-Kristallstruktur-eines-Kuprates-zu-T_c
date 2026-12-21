#!/bin/bash
# replaces job3090b.sh (its twists used phi = lowest MF orbitals -> reordered branch on 16x8, rho_x = -0.138). New vafqmc_mf.py selects the
# orbitals adiabatically connected to the A=0 Fermi sea. Homogeneous twists x and y, then energy variance; stripe twists dropped
# (stripe MF Fermi level near-degenerate -> adiabatic selection ambiguous, state 1.1 above homogeneous). Then job3090c.done -> pull -> destroy.
cd /workspace/ahm; source env.sh
for v in CONTAINER_ID CONTAINER_API_KEY; do
  [ -z "${!v}" ] && export $v="$(tr '\0' '\n' < /proc/1/environ | sed -n "s/^$v=//p")"; done
export JAX_PLATFORMS=cuda XLA_PYTHON_CLIENT_PREALLOCATE=false VAFQMC_QR=2
O="16 8 54 54 8.0 --tp -0.19 --tpp 0.18 --apbcy --af 0.1 --af0 0.3 --f32 --chains 2048 --chunk 256 --nsub 4 --sr_eps 0.01 --kl 0.01 --maxstep 1 --ndev 1 --mf 4 --tau 0.5 --burn 200 --neval 320 --every 10"
vr() { local tag=$1; shift; [ -f $tag.json ] && return; echo "$tag $(date -u)" >> job.log; python -u vafqmc_par.py "$@" $tag > $tag.out 2>&1; }
TW="--A 0.05 --lr 0.1 --decay 50 --navg 30 --iters 100"
vr v168xa_hom $O $TW --init v168_hom.pkl --seed 93
vr v168ya_hom $O $TW --init v168_hom.pkl --seed 95 --twist_dir y
vr v168h2_hom $O --init v168_hom.pkl --iters 0 --seed 96 --h2
echo "done c $(date -u)" >> job.log; date > job3090c.done
for i in $(seq 1 180); do [ -f pulled ] && break; sleep 60; done
K=""; [ -n "$CONTAINER_API_KEY" ] && K="--api-key $CONTAINER_API_KEY"
if [ -f pulled ]; then echo y | vastai destroy instance $CONTAINER_ID $K; else echo y | vastai stop instance $CONTAINER_ID $K; fi
