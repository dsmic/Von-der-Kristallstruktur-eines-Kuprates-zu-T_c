# 18.12.: 16x8 Hg redo (v168_hom sat 0.0115 from a phi level crossing at D0 ~0.09; rho_a 40 % below the twist values):
# both branches from v168_hom with D0 -> 0.20 (A, AF phi, gap 0.093) / 0.0 (B, paramagnetic phi, gap 0.082), --phi_gap 0.03,
# test format 512 x 4, chunk 64, 240 it, then --rho_a --corr (512 x 320). Waits for the st8 next job to finish first (same loop).
rm -f pulled
cd /workspace/ahm; source env.sh; export JAX_PLATFORMS=cuda XLA_PYTHON_CLIENT_PREALLOCATE=false VAFQMC_QR=2
H="16 8 54 54 8.0 --tp -0.19 --tpp 0.18 --apbcy --af 0.1 --af0 0.3 --f32 --chains 512 --chunk 64 --nsub 4 --sr_eps 0.01 --kl 0.01 --maxstep 1 --ndev 1 --mf 4 --tau 0.5 --burn 200 --every 10 --phi_gap 0.03"
for B in A B; do
  T=v168_$B
  echo "$T $(date -u)" >> job.log
  python -u vafqmc_par.py $H --init v168_${B}start.pkl --lr 0.2 --decay 150 --kl_decay --iters 240 --navg 50 --neval 0 --seed 7$((RANDOM%90+10)) $T > $T.out 2>&1
  [ -f $T.json ] && python -u vafqmc_par.py $H --init $T.pkl --iters 0 --neval 320 --rho_a --corr --seed 8$((RANDOM%90+10)) ${T}_rhoa > ${T}_rhoa.out 2>&1
done
date > next_168.done
