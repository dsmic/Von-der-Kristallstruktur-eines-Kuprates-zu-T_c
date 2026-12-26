#!/bin/bash
# vast RTX 3060 (v3060f), 26.12.2026: can the NQS find the soft response? 4x4, 7+7, U 8, periodic, Xu hoppings (t' -0.2): exact E -12.0985 (A = 0), rho 0.056 at A = 0.1; NQS so far -12.025 and 0.085.
# 1. better training without a field, three ways, all from nxu_A0: more samples; with spin-flip projection; larger network (fresh). Aim: error below 0.03 t.  2. the best of them at A = 0.1: rho.
# 3. detour: trained at A = 0.25 (missing response costs 0.06 t there instead of 0.009 t), then back to A = 0.1; control: the state of step 2 trained at A = 0.1 for the same number of steps.
cd /workspace/ahm; rm -f pulled; [ -f nqs_ok ] || bash vast_setup.sh > setup_nqs.log 2>&1; [ -f setup.done ] || { echo "setup failed" >> nqs44.log; exit 1; }; source env.sh; export JAX_PLATFORMS=cuda
B="--tp -0.2 --tpp 0.0 --heads 4 --cy --neval 131072 --chunk 1024"
r() { [ -f $1.json ] && return; echo "$1 $(date +%d.%H:%M)" >> nqs44.log; T=$1; A=$2; shift 2; for a in 1 2; do python -u nqs_sbp.py 4 4 7 7 8 $A $T $B "$@" --resume > $T.out 2>&1 < /dev/null; [ -f $T.json ] && break; done; echo "$T $(python -c "import json; j=json.load(open('$T.json')); print(j['E'], j.get('dE'), {k: j[k] for k in j if 'rho' in k.lower()})")" >> nqs44.log; }
# The cost is the float64 product J J^T: 8 ns^2 P / 190 GFLOPS on a 3060 = 5 s per step for ns 2048 and d 32, 20 s for ns 4096 (first attempt, stopped after 15 min).
S="--d 32 --layers 4"; L="--ns 2048 --chains 1024"
r x_sp 0.0 $S --spinproj $L --iters 500 --decay 250 --init nxu_A0.mpack
r x_ns 0.0 $S --ns 4096 --chains 2048 --iters 250 --decay 150 --init nxu_A0.mpack
r x_big 0.0 --d 48 --layers 4 --spinproj $L --iters 600 --decay 250
b=$(python -c "import json; print(min(('x_ns', 'x_sp', 'x_big'), key=lambda t: json.load(open(t + '.json'))['E']))"); echo "best: $b" >> nqs44.log
case $b in x_ns) O="$S";; x_sp) O="$S --spinproj";; *) O="--d 48 --layers 4 --spinproj";; esac; O="$O $L --current --decay 200"
r x_A0.1 0.1 $O --iters 400 --init $b.mpack; r x_A0.25 0.25 $O --iters 400 --init $b.mpack; r x_back0.1 0.1 $O --iters 400 --init x_A0.25.mpack; r x_ctrl0.1 0.1 $O --iters 400 --init x_A0.1.mpack; date > nqs44.done
