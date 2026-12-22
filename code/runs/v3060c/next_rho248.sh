#!/bin/bash
# vast RTX 3060 no. 1, from 22.12.2026: local and transverse stiffness (current along y, q = 2pi/24) at the Xu point on 24x8 (84+84), same protocol as 24x6
# (job3060c.sh). Paired state xb in rounds over the four PBC/APBC points, 120 batches per block, so that every round gives a complete intermediate result
# (code/elong_ana.py 8); after round 1 the unpaired state at 5 generic twists. Out of memory: repeated with chunk 2.
rm -f pulled
source env.sh; export XLA_PYTHON_CLIENT_PREALLOCATE=false VAFQMC_QR=2 JAX_PLATFORMS=cuda
C="24 8 84 84 8.0 --tp -0.2 --nambu --mf 4 --tau 0.5 --f32 --ndev 1 --chains 512 --nsub 4 --iters 0 --burn 100 --rho_a --rho_q 1 --rho_dir y"
s=6900; r() { T=$1; shift; s=$((s+1)); [ -f $T.json ] && return
  for ch in 4 2; do echo "$T chunk $ch $(date -u)" >> job.log; python -u vafqmc_par_s.py $C "$@" --chunk $ch --seed $s $T > $T.out 2>&1; [ -f $T.json ] && return; mv $T.out $T.failed$ch.txt; done; }
PR="--nproj 16 --n0 168 --neval 120 --mu_center 0.1 --init xb.pkl"
round() { R=$1; for j in "0 0" "-0.5 -0.5" "-0.5 0" "0 -0.5"; do set -- $j; r el_24x8_$1_$2_$R --nproj 16 --n0 168 --neval 120 --mu_center 0.1 --init xb.pkl --tsx=$1 --tsy=$2; done; }
round 1
python - > mu_n248.txt <<'P'
import subprocess
tw = "0.25 0.167\n0.333 0.125\n0.188 0.111\n0.438 0.278\n0.241 0.344\n"
print(subprocess.run(["python", "mu_twists.py", "xc2n_n.pkl", "24", "8", "168"], input=tw, capture_output=True, text=True).stdout, end="")
P
while read sx sy mu gap; do r en_24x8_${sx}_${sy} --nproj 16 --n0 168 --neval 40 --init xc2n_n.pkl --set alpha0:3=$mu --tsx $sx --tsy $sy; done < mu_n248.txt
round 3   # round 2 and the other half of round 4: vast no. 2 (code/runs/v3060d/next_xcC.sh)
r el_24x8_0_0_4 $PR --tsx=0 --tsy=0; r el_24x8_-0.5_-0.5_4 $PR --tsx=-0.5 --tsy=-0.5
echo "rho248 done $(date -u)" >> job.log
