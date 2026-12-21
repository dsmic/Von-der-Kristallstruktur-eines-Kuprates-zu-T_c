# 19.12.: evaluations of the Roth runs, split (combined --pair --rho_a --rho_q eval ran out of GPU memory: 'No valid config found'):
# energy + P_d with chunk 8, then rho_a + rho_q 1 with chunk 4; 512 x 160 samples each.
rm -f pulled
cd /workspace/ahm; source env.sh; export JAX_PLATFORMS=cuda XLA_PYTHON_CLIENT_PREALLOCATE=false VAFQMC_QR=2
C="12 12 60 60 4.0 --nambu --mf 4 --tau 0.5 --mu0 -0.45 --af0 0.0 --nproj 16 --n0 120 --f32 --chains 512 --nsub 4 --burn 200 --every 10 --iters 0 --neval 160"
for D in 0.2 0.5; do
  [ -f roth_d$D.pkl ] || continue
  [ -f roth_d${D}_pair.json ] || { echo "roth_d${D}_pair $(date -u)" >> job.log; python -u vafqmc_par.py $C --dd0 $D --chunk 32 --pair --init roth_d$D.pkl --seed 81$RANDOM roth_d${D}_pair > roth_d${D}_pair.out 2>&1; }
  [ -f roth_d${D}_rho.json ] || { echo "roth_d${D}_rho $(date -u)" >> job.log; python -u vafqmc_par.py $C --dd0 $D --chunk 4 --rho_a --rho_q 1 --init roth_d$D.pkl --seed 82$RANDOM roth_d${D}_rho > roth_d${D}_rho.out 2>&1; }
done
date > next_ev.done
