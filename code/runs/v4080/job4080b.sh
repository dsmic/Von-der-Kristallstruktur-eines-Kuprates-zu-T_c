#!/bin/bash
# 18.12.2026 4080 SUPER, after stopping v1616_hom (homogeneous canonical phi = open shell at 112 PBC, gap 0 for any C4-symmetric phi):
# test "twist retraining unnecessary" (theta(A) = theta0 + O(A^2) -> curvature at fixed theta0 = full variational stiffness):
# eval-only twist A=0.025 x and y with the UNRETRAINED v1616_st16 parameters. Compare: x retrained 100 it rho_x = 0.0191(1); y box it-60 eval.
# 1024 chains x neval 640 (= 655360 samples as v1616xa; 2048 complex chains need ~11 GB in the sweep). Then job4080b.done -> pull -> destroy.
cd /workspace/ahm
source env.sh
for v in CONTAINER_ID CONTAINER_API_KEY; do
  [ -z "${!v}" ] && export $v="$(tr '\0' '\n' < /proc/1/environ | sed -n "s/^$v=//p")"; done
export JAX_PLATFORMS=cuda XLA_PYTHON_CLIENT_PREALLOCATE=false VAFQMC_QR=2
vr() { local tag=$1; shift; [ -f $tag.json ] && return; echo "$tag $(date -u)" >> job.log; python -u vafqmc_par.py "$@" $tag > $tag.out 2>&1; }
E="16 16 112 112 8.0 --stripe 16 --stripe_dir x --af 0.1 --f32 --chains 1024 --chunk 64 --nsub 4 --ndev 1 --mf 4 --tau 0.5 --burn 200 --neval 640 --every 10 --A 0.025 --iters 0 --init v1616_st16.pkl"
vr v1616xa0_ev $E --twist_dir x --seed 191
vr v1616ya0_ev $E --twist_dir y --seed 192
echo "done b $(date -u)" >> job.log; date > job4080b.done
for i in $(seq 1 180); do [ -f pulled ] && break; sleep 60; done
K=""; [ -n "$CONTAINER_API_KEY" ] && K="--api-key $CONTAINER_API_KEY"
if [ -f pulled ]; then echo y | vastai destroy instance $CONTAINER_ID $K; else echo y | vastai stop instance $CONTAINER_ID $K; fi
