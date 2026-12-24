# common part of the runs "stiffness against projection time tau" (23./24.12.2026): canonical homogeneous unpaired states, U 8, doping 1/8, every tau trained with the same protocol
# from the same mean-field parameters (init_layers.py), then E and rho_a (x, y). Caller sets D (results directory), PY, LOG. On 4x4 with the Xu hoppings rho is 52 % above the exact
# value at tau 0.5 and falls with tau. Reading fixed beforehand: change from tau 0.25 to 0.75 below 10 %: the values hold; above 25 %: absolute values not usable; in between: a band.
r() { local T=$1 ch=$2; shift 2; [ -f $D/$T.json ] && return; for c in $ch $((ch / 2)) $((ch / 4)); do echo "$T chunk $c $(date -u)" >> $LOG; $PY -u vafqmc_par.py "$@" --chunk $c $D/$T > $D/$T.out 2>&1; [ -f $D/$T.json ] && break; mv $D/$T.out $D/$T.failed$c.txt; done; }
O="--sr_eps 0.01 --kl 0.01 --maxstep 0.05 --lr 0.1 --decay 150 --navg 50 --phi_gap 0.03 --burn 200 --neval 0"; Q="--f32 --ndev 1 --chains 512 --every 10 --af 0.05 --af0 0.0"
tr() { r $1 32 $2 $Q --mf $4 --tau $5 $O --iters $6 --nsub $7 --init $3$4.pkl --seed $8; }                                    # tag cell init-prefix layers tau iterations nsub seed
ev() { [ -f $3 ] && r ${1}_ev 16 $2 $Q --mf $4 --tau $5 --nsub 4 --iters 0 --burn 100 --neval $6 --rho_a --init $3 --seed $7; }   # tag cell parameters layers tau batches seed
