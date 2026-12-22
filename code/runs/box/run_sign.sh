#!/bin/bash
# Box, 22./23.12.2026: two cheap tests against the small average sign of the paired state (Xu point, 12x12, xb.pkl, twist (0.222, 0.062)); suggestion of an
# outside look (subagent). Baseline: xb there E/N -0.7405(17), <s> 0.068, 61440 samples.
#  (1) sg_tr: 60 more iterations with the penalty 10 (0.2 - <s>)^2, then sg_ev (81920 samples). Refuted if E/N rises by more than 0.001 before <s> reaches 0.15.
#  (3) gc_*: the same xb parameters without number projection; propagator mu adjusted until <N> = 126, then gc_ev (81920 samples).
# Waits for the 24x6 blocks (rho.done).
until [ -f ~/tmp/vafqmc_elong/rho.done ]; do sleep 30; done
cd "$(dirname "$0")"; rm -f sign.done; source ~/anaconda3/etc/profile.d/conda.sh; conda activate NetKet
export JAX_PLATFORMS=cuda XLA_PYTHON_CLIENT_PREALLOCATE=false VAFQMC_QR=2 JAX_DEFAULT_MATMUL_PRECISION=highest
C="12 12 63 63 8.0 --tp -0.2 --nambu --mf 4 --tau 0.5 --f32 --ndev 1 --chains 512 --nsub 4 --every 10 --tsx 0.222 --tsy 0.062"; R="--nproj 16 --n0 126 --mu_center 0.1 --chunk 16"
r() { T=$1; shift; [ -f $T.json ] || { echo "$T $(date)" >> sign.log; python -u vafqmc_par.py $C "$@" $T > $T.out 2>&1; }; }
#  (2) canonical (unpaired), PBC, same start (xc.pkl), settings and seed as the control xcA (E/N -0.7379(11), <s> 0.215; start xc -0.7350(5), 0.479): xcK coupled fields
#      (--jfield 1), xcS penalty 10 (0.4 - <s>)^2, xcKS both. Refuted if <s> does not rise at equal energy.
H="12 12 63 63 8.0 --tp -0.2 --af 0.05 --af0 0.0 --f32 --ndev 1 --chains 512 --chunk 64 --nsub 4 --mf 4 --tau 0.5 --every 10"
O="--sr_eps 0.01 --kl 0.01 --maxstep 0.05 --lr 0.1 --decay 150 --navg 30 --iters 150 --phi_gap 0.03 --burn 200 --neval 0 --init xc.pkl --seed 6801"
c() { T=$1; shift; [ -f ${T}_pbc.json ] || { echo "$T $(date)" >> sign.log; python -u vafqmc_par.py $H $O "$@" $T > $T.out 2>&1; python -u vafqmc_par.py $H --iters 0 --burn 100 --neval 320 --init $T.pkl --seed 6804 ${T}_pbc > ${T}_pbc.out 2>&1; }; }
c xcK --jfield 1; c xcS --sign_target 0.4; c xcKS --jfield 1 --sign_target 0.4
r sg_tr $R --init xb.pkl --sign_target 0.2 --sign_lam 10 --burn 200 --sr_eps 0.01 --kl 0.01 --maxstep 0.05 --lr 0.1 --decay 150 --navg 20 --iters 60 --neval 0 --seed 8101
r sg_ev $R --init sg_tr.pkl --iters 0 --burn 100 --neval 160 --pair --seed 8102
python -c "import pickle; print(float(pickle.load(open('xb_tw.pkl','rb'))['alpha'][4]))" > gc_mu.txt   # xb_tw: xb after centring at this twist
for k in 1 2 3; do   # secant search for <N> = 126
  mu=$(tail -1 gc_mu.txt); r gc_$k --init xb.pkl --set alpha:4=$mu --chunk 32 --iters 0 --burn 60 --neval 24 --seed 811$k
  python - <<'P' >> gc_mu.txt
import json, glob
m = [float(l) for l in open("gc_mu.txt")]; N = [json.load(open(f"gc_{k}.json"))["N"] for k in range(1, len(m) + 1)]
s = (N[-1] - N[-2]) / (m[-1] - m[-2]) if len(m) > 1 and abs(m[-1] - m[-2]) > 1e-6 else 8.0
print(m[-1] + max(-1.5, min(1.5, (126 - N[-1]) / (s if s > 1 else 8.0))))
P
done
r gc_ev --init xb.pkl --set alpha:4=$(tail -1 gc_mu.txt) --chunk 32 --iters 0 --burn 100 --neval 160 --pair --seed 8120
date > sign.done
