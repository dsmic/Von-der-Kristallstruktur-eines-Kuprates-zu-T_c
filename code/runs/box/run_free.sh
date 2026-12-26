#!/bin/bash
# box, 25.12.2026: test of the response factors without a sign problem (long projection possible). tau = effective time (hopping and interaction strength of the propagator fixed to 1).
# att: attractive Hubbard model U -4, 8x8, <N> 56, s-wave pairing, unprojected; exact stiffness 0.157(4) (own DQMC, notes/tutorial_dqmc.md), exact energy -166.479(5) at N 56 (AFQMC).
# half: U 8, t' 0, 8x8 half filling (Mott insulator, stiffness ~0), exact energy -33.68(3) (Qin, Shi, Zhang 2016). Times 0.42 (4 steps), 1.0 (8), 2.0 (16); one and two factors, --allflip.
# Reading fixed beforehand: passed if two factors at 0.42 agree with the value at 2.0 (and with 0.157 for att) better than one factor, or if both already agree. Starts after run_fac2.sh.
cd ~/tmp/free; until [ -f ../facn/fac2.done ]; do sleep 20; done
export XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_MEM_FRACTION=0.95 VAFQMC_QR=2 JAX_PLATFORMS=cuda; PY=${PY:-python}
r() { local N=$1 cs=$2; shift 2; [ -f $N.json ] && return; for ch in $cs; do echo "$N chunk $ch $(date +%d.%H:%M)" >> free.log; $PY -u vafqmc_par.py 8 8 "$@" --f32 --ndev 1 --chains 512 --nsub 4 --chunk $ch $N > $N.out 2>&1 < /dev/null; [ -f $N.json ] && break; mv $N.out $N.failed$ch.txt; done; }
T="--sr_eps 0.01 --kl 0.01 --maxstep 0.05 --lr 0.1 --decay 150 --navg 40 --iters 120 --every 20 --burn 100 --neval 0"; M="--iters 0 --burn 100 --rho_a --rho_fac2 --allflip --dump"
A="28 28 -4.0 --nambu"; H="32 32 8.0"
for v in "0.42 4 160" "1.0 8 120" "2.0 16 80"; do set -- $v
  r ta_$1 "32 16 8" $A --mf $2 --tau $1 $T --mu -2.1 --n_target 56 --mu_gain 0.005 --freeze alpha:0,c --init iatt$2.pkl --seed 51
  r c_$1 "32 16 8" $A --mf $2 --tau $1 --iters 0 --burn 100 --neval 40 --init ta_$1.pkl --seed 52      # <N> of the trained state, then the propagator mu for 56
  mu=$($PY -c "import json,pickle; j=json.load(open('c_$1.json')); print(round(float(pickle.load(open('ta_$1.pkl','rb'))['alpha'][4]) + (56 - j['N']) / max(2 * $1 * 8., 4.), 4))"); echo "att $1: propagator mu $mu" >> free.log
  r a_$1 "16 8 4" $A --mf $2 --tau $1 $M --neval $3 --mu_e -2.1 --init ta_$1.pkl --set alpha:4=$mu --seed 53
  r th_$1 "64 32 16" $H --mf $2 --tau $1 $T --phi_gap 0.03 --freeze alpha:0,c,alpha:1,alpha:2,alpha0:0,alpha0:1 --init ihalf$2.pkl --seed 54
  r h_$1 "32 16 8" $H --mf $2 --tau $1 $M --neval $3 --init th_$1.pkl --seed 55; done; date > free.done
