#!/bin/bash
# vast RTX 3060 (v3060e), 25.12.2026 (first planned for the box): do the Hg hoppings (t' -0.19, t'' 0.18, U 8) want d-wave pairing at 1/8 doping on 12x12? tau 0.35 (effective time 0.42, sign close to 1), 126 electrons fixed.
# hb: paired (start Delta0 0.1), hn: unpaired; both from the unpaired state th0375, 80 iterations at the twist (0.438, 0.278) (largest shell gap), propagator strength fixed (alpha:0, c).
# hbn: hb with the pairing removed, untrained (at the Xu point the lowest unpaired state). Energies at five twists. Control: Xu point, tr35 paired and with the pairing removed, four twists
# (there the gain was 0.0026(7) per site at tau 0.5). Reading fixed beforehand: Hg gain = min(hn, hbn) - hb per site; > 0.001 and > 3 sigma: the model wants pairing in this ansatz;
# |gain| < 0.0005: no pairing of the size of the Xu point; the control has to show a gain, otherwise the test says nothing. Evaluation: code/hgpair_ana.py.
cd /workspace/ahm; rm -f pulled; source env.sh
export XLA_PYTHON_CLIENT_PREALLOCATE=false VAFQMC_QR=2 JAX_PLATFORMS=cuda; PY=${PY:-python}; C="12 12 63 63 8.0 --nambu --mf 4 --tau 0.35 --f32 --ndev 1 --chains 512 --nsub 4"; HG="--tp -0.19 --tpp 0.18"; XU="--tp -0.2"
P="--nproj 16 --n0 126 --mu_center 0.1"; T="--freeze alpha:0,c,alpha:4 --sr_eps 0.01 --kl 0.01 --maxstep 0.05 --lr 0.1 --decay 150 --navg 20 --iters 80 --every 10 --burn 60 --neval 0"
r() { local N=$1 cs=$2; shift 2; [ -f $N.json ] && return; for ch in $cs; do echo "$N chunk $ch $(date +%d.%H:%M)" >> hg.log; $PY -u vafqmc_par.py $C "$@" --chunk $ch $N > $N.out 2>&1 < /dev/null; [ -f $N.json ] && break; mv $N.out $N.failed$ch.txt; done; }
r hb "16 8 4" $HG $P $T --tsx 0.438 --tsy 0.278 --init hst_d0.1.pkl --set alpha:4=-2.4 --seed 6101
r hn "32 16 8" $HG ${T/alpha:4/alpha:4,alpha:5,alpha0:3,alpha0:4} --mu 0 --phi_gap 0.02 --tsx 0.438 --tsy 0.278 --init hst_d0.pkl --seed 6102
[ -f hbn.pkl ] || $PY -c "import pickle,numpy as np; p=pickle.load(open('hb.pkl','rb')); p={k:np.array(v,float) for k,v in p.items()}; p['alpha'][5]=0; p['alpha0'][4]=0; pickle.dump(p,open('hbn.pkl','wb'))"
paired() { r $1_$3_$4 "16 8 4" $2 $P --iters 0 --burn 60 --neval 60 --pair --init $1.pkl --tsx $3 --tsy $4 --seed 62$5; }
unpaired() { local m=$(echo "$3 $4" | $PY mu_twists.py $1.pkl 12 12 126 | tail -1); set -- "$@" $m; echo "$1 $3 $4: mu0 $8 gap $9" >> hg.log; r $1_$3_$4 "32 16 8" $2 --mu 0 --iters 0 --burn 60 --neval 40 --init $1.pkl --set alpha:4=$8,alpha:5=0,alpha0:3=$8,alpha0:4=0 --tsx $3 --tsy $4 --seed 63$5; }
k=10; for w in "0.438 0.278" "0.375 0.056" "0.344 0.241" "0.333 0.125" "0 0"; do k=$((k + 1)); paired hb "$HG" $w $k; unpaired hbn "$HG" $w $k; unpaired hn "$HG" $w $k; done; date > hg.done
for w in "0.438 0.278" "0.375 0.056" "0.25 0.167" "0.389 0.312"; do k=$((k + 1)); paired tr35 "$XU" $w $k; unpaired xtr35_n "$XU" $w $k; done; date > hgpair.done

# second part of the queue: homogeneous paired state on 12x12, U 8, <N> 126 (doping 1/8), hoppings of Wang et al. (2x2 cellular DMFT, arXiv:2611.39040, fig. 1, their D_s / 4):
# wa: t' 0, t'' 0 -> 0.037(2);  wb: t' -0.3, t'' 0.2 -> 0.055(2). Same procedure as for the Xu point (t' -0.2, t'' 0: 0.057(2)): tau 0.35, propagator strength fixed (effective time 0.42), training at the twist
# (0.222, 0.062), one response factor at the PBC/APBC boundaries, propagator mu set for <N> 126 from a short run.
cd /workspace/ahm; source env.sh
export XLA_PYTHON_CLIENT_PREALLOCATE=false VAFQMC_QR=2 JAX_PLATFORMS=cuda; PY=${PY:-python}; C="12 12 63 63 8.0 --nambu --mf 4 --tau 0.35 --f32 --ndev 1 --chains 512 --nsub 4"
r() { local N=$1 cs=$2; shift 2; [ -f $N.json ] && return; for ch in $cs; do echo "$N chunk $ch $(date +%d.%H:%M)" >> wang.log; $PY -u vafqmc_par.py $C "$@" --chunk $ch $N > $N.out 2>&1 < /dev/null; [ -f $N.json ] && break; mv $N.out $N.failed$ch.txt; done; }
declare -A H=([wa]="--tp 0.0 --tpp 0.0" [wb]="--tp -0.3 --tpp 0.2")
for s in wa wb; do r t_$s "32 16 8" ${H[$s]} --tsx 0.222 --tsy 0.062 --mu 1.7 --n_target 126 --mu_gain 0.005 --freeze alpha:0,c --init i$s.pkl --sr_eps 0.01 --kl 0.01 --maxstep 0.05 --lr 0.1 --decay 150 --navg 20 --iters 80 --every 10 --burn 60 --neval 0 --seed 71
  for b in "0 0" "-0.5 -0.5" "0 -0.5"; do set -- $b; r c_${s}_$1_$2 "16 8" ${H[$s]} --iters 0 --burn 40 --neval 12 --tsx=$1 --tsy=$2 --init t_$s.pkl --seed 72
    mu=$($PY -c "import json,pickle; j=json.load(open('c_${s}_$1_$2.json')); print(round(float(pickle.load(open('t_$s.pkl','rb'))['alpha'][4]) + max(-1.5, min(1.5, (126 - j['N']) / 6.4)), 4))"); echo "$s $1 $2: propagator mu $mu" >> wang.log
    r e_${s}_$1_$2_1 "8 4 2" ${H[$s]} --iters 0 --burn 50 --neval 60 --rho_a --rho_fac --phase 0.25 --dump --tsx=$1 --tsy=$2 --init t_$s.pkl --set alpha:4=$mu --seed 73; done; done; date > wang.done
