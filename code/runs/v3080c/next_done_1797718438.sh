# 19.12.: (1) R1 pair eval rerun (chunk 32; R2 pair ran with chunk 8 -> speed comparison);
# (2) unpaired calibration on the same lattice/estimators: Delta0 = 0.02 fixed, propagator Delta = 0, mu0 on the 4-fold shell (-0.26795),
#     t'0 = t''0 = 0 fixed (shell energy fixed) -> Fermi sea with the open shell 3/4 filled symmetrically; D_AF0 and propagator free.
rm -f pulled
cd /workspace/ahm; source env.sh; export JAX_PLATFORMS=cuda XLA_PYTHON_CLIENT_PREALLOCATE=false VAFQMC_QR=2
C="12 12 60 60 4.0 --nambu --mf 4 --tau 0.5 --mu0 -0.45 --af0 0.0 --nproj 16 --n0 120 --f32 --chains 512 --nsub 4 --burn 200 --every 10 --iters 0 --neval 160"
D=0.2
[ -f roth_d${D}_pair.json ] || { echo "roth_d${D}_pair $(date -u)" >> job.log; python -u vafqmc_par.py $C --dd0 $D --chunk 32 --pair --init roth_d$D.pkl --seed 81$RANDOM roth_d${D}_pair > roth_d${D}_pair.out 2>&1; }
F="12 12 60 60 4.0 --nambu --mf 4 --tau 0.5 --mu0 -0.26795 --af0 0.0 --dd0 0.02 --nproj 16 --n0 120 --f32 --chains 512 --nsub 4 --burn 200 --every 10 --freeze alpha0:0,alpha0:1,alpha0:3,alpha0:4,alpha:5"
T=roth_free
[ -f $T.json ] || { echo "$T $(date -u)" >> job.log; python -u vafqmc_par.py $F --chunk 16 --sr_eps 0.01 --kl 0.01 --maxstep 0.05 --lr 0.1 --decay 150 --navg 30 --iters 150 --neval 0 --seed 97$RANDOM $T > $T.out 2>&1; }
[ -f $T.pkl ] && [ ! -f ${T}_rho.json ] && { echo "${T}_rho $(date -u)" >> job.log; python -u vafqmc_par.py $F --chunk 8 --iters 0 --neval 160 --rho_a --rho_q 1 --init $T.pkl --seed 82$RANDOM ${T}_rho > ${T}_rho.out 2>&1; }
[ -f $T.pkl ] && [ ! -f ${T}_pair.json ] && { echo "${T}_pair $(date -u)" >> job.log; python -u vafqmc_par.py $F --chunk 32 --iters 0 --neval 160 --pair --init $T.pkl --seed 83$RANDOM ${T}_pair > ${T}_pair.out 2>&1; }
date > next_q3.done
