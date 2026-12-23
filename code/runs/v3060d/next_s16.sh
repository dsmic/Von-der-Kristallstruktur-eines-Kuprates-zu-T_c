#!/bin/bash
# vast RTX 3060 no. 2, 23.12.2026: 16x16 at doping 1/8 (112+112), stage 1 with transferred parameters (no training): energies, average sign, d-wave pair correlations.
# All states at the SAME boundary, antiperiodic in x and y: closed shell for all of them (phi_MF gaps: stripe period 8 0.229, period 16 0.040, homogeneous 0.059 / 0.056).
# Unpaired (canonical): s16_p8 (half-filled stripe, 16x8 ys8), s16_p16 (filled stripe, ys16), s16_hA / s16_hC (homogeneous, 12x12 xcA / shorter trained xc, better sign); stripes with
# local stiffness (--rho_a; period 8 measured on the box by the reviewer: 0.0102, x -0.0023(3), y 0.0226(8), E/N -0.74436(50)). s16_sn: the period-8 stripe once more in the Nambu form (Delta = 0) for the vertex part of the pair correlations, the partner of s16_sb.
# Paired: s16_b (homogeneous, xb), s16_sb (stripe period 8 + pairing, 16x8 ysb): first a short projected run whose gauge centring finds the propagator mu for <N> = 224 (c_*),
# then the measurement without projection, sampled with --phase. Code version of 23.12. in s1/ (results written one level up).
rm -f pulled
cd /workspace/ahm; source env.sh; export XLA_PYTHON_CLIENT_PREALLOCATE=false VAFQMC_QR=2 JAX_PLATFORMS=cuda; cd s1
r() { local T=$1 ch=$2; shift 2; [ -f ../$T.json ] && return; for c in $ch $((ch / 2)) $((ch / 4)); do echo "$T chunk $c $(date -u)" >> ../job.log; python -u vafqmc_par.py "$@" --chunk $c ../$T > ../$T.out 2>&1; [ -f ../$T.json ] && break; mv ../$T.out ../$T.failed$c.txt; done; }
G="16 16 112 112 8.0 --tp -0.2 --mf 4 --tau 0.5 --f32 --ndev 1 --chains 512 --nsub 4 --iters 0"
C="$G --apbcx --apbcy --burn 100 --pair"; N="$G --nambu --tsx=-0.5 --tsy=-0.5"
r s16_p8  32 $C --stripe 8  --stripe_dir x --init ys8.pkl  --neval 240 --seed 8101
r s16_p16 8 $C --stripe 16 --stripe_dir x --init ys16.pkl --neval 160 --rho_a --seed 8102
r s16_hA  32 $C --af 0.05 --af0 0.0 --init xcA.pkl --neval 400 --seed 8103
r s16_hC  32 $C --af 0.05 --af0 0.0 --init xc.pkl --neval 400 --seed 8104
mu() { python -c "import pickle; print(round(float(pickle.load(open('../$1.pkl','rb'))['alpha'][4]) + $2, 4))"; }
r c_s16_b  8 $N --nproj 16 --n0 224 --mu_center 0.1 --burn 60 --neval 2 --init xb.pkl --set alpha:4=-3.1 --seed 8105
[ -f ../c_s16_b.pkl ] && r s16_b  8 $N --phase 0.25 --burn 100 --neval 60 --pair --init xb.pkl --set alpha:4=$(mu c_s16_b 0.062) --seed 8106
r c_s16_sb 8 $N --stripe 8 --stripe_dir x --nproj 16 --n0 224 --mu_center 0.1 --burn 60 --neval 2 --init ysb.pkl --seed 8107
[ -f ../c_s16_sb.pkl ] && r s16_sb 8 $N --stripe 8 --stripe_dir x --phase 0.25 --burn 100 --neval 60 --pair --init ysb.pkl --set alpha:4=$(mu c_s16_sb 0.0) --seed 8108
TWIST=-0.5,-0.5 STRIPE_DIR=x python can2nambu.py ys8.pkl ys8n16.pkl 16 16 224 0.0 > ys8n16.txt 2>&1
r s16_sn 8 $N --stripe 8 --stripe_dir x --burn 60 --neval 40 --pair --init ys8n16.pkl --seed 8109
# two controls on 12x12 at the twist of the stripe (0, 0.13) (review 23.12., F4 and recommendation): xsbn = paired stripe xsb with the pairing removed (closed shell, gap 0.064),
# xb_013 = homogeneous paired state at the same twist (projected as the earlier evaluations)
D="12 12 63 63 8.0 --tp -0.2 --nambu --mf 4 --tau 0.5 --f32 --ndev 1 --chains 512 --nsub 4 --iters 0 --tsx 0 --tsy 0.13 --burn 100 --pair"
r xsbn   16 $D --stripe 12 --stripe_dir x --init xsb.pkl --set alpha:4=-1.2621,alpha:5=0,alpha0:3=-1.2621,alpha0:4=0 --neval 320 --seed 8110
r xb_013 16 $D --nproj 16 --n0 126 --mu_center 0.1 --init xb.pkl --neval 360 --seed 8111
echo "s16 done $(date -u)" >> ../job.log
