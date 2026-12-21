# 18.12.: other phi branch for the small clusters (16x16 lesson: the better branch need not sit at a crossing, rho differed by 20 %):
# 8x6 hom (t'0,t''0,D0) -> (-0.288,0.278,0.25) gap 0.052; 8x6 noaf -> (-0.233,0.269) gap 0.116; 12x6 tau 0.5 -> (-0.104,-0.049,0.0) gap 0.061
# (each: one shell of 4 orbitals per spin occupied differently). Original format 2048 x 4, 240 it, --phi_gap 0.03, then --rho_a 2048 x 320.
rm -f pulled
cd /workspace/ahm; source env.sh; export JAX_PLATFORMS=cuda XLA_PYTHON_CLIENT_PREALLOCATE=false VAFQMC_QR=2
C="--f32 --chains 2048 --chunk 64 --nsub 4 --sr_eps 0.01 --kl 0.01 --maxstep 1 --ndev 1 --mf 4 --tau 0.5 --burn 200 --every 10 --phi_gap 0.03"
H="--tp -0.19 --tpp 0.18"
rb() { local T=$1; local S=$2; shift 2
  [ -f $T.json ] || { echo "$T $(date -u)" >> job.log; python -u vafqmc_par.py "$@" $C --init $S --lr 0.2 --decay 150 --kl_decay --iters 240 --navg 50 --neval 0 --seed $((RANDOM%900+100)) $T > $T.out 2>&1; }
  [ -f $T.json ] && [ ! -f ${T}_rhoa.json ] && { echo "${T}_rhoa $(date -u)" >> job.log; python -u vafqmc_par.py "$@" $C --init $T.pkl --iters 0 --neval 320 --rho_a --seed $((RANDOM%900+100)) ${T}_rhoa > ${T}_rhoa.out 2>&1; }
}
rb s86_homB  s86_homB_start.pkl  8 6 20 20 8.0 $H --apbcx --apbcy
rb s86_noafB s86_noafB_start.pkl 8 6 20 20 8.0 $H --apbcx --apbcy --af_off
rb mc126B    mc126B_start.pkl    12 6 30 30 8.0 $H --apbcx
date > branchB.done
