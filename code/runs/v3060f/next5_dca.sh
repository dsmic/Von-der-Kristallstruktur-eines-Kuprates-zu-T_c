#!/bin/bash
# GPU, 26.12.2026: DCA on 2x2 (cdmft_dca.py) with 24 bath spin orbitals and the bath fit of Wang et al., doping 0.125: Hg, Xu, t' = t'' = 0, each from the DCA result with 16 (data/cdmft/dca/*_wang.json).
# Cellular DMFT with the same bath and fit: Hg 0.051, Xu 0.028, t' = 0 0.033; DCA with 16: Xu 0.063, t' = 0 0.064.
cd /workspace/ahm; rm -f pulled; source env.sh; export XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_PLATFORMS=cuda SOLVER=gpu NBK=3 BETA=314.159 WP=0 WC=7.5 TOL=5e-4 ANDERSON=4 MIX=.7 ITER=30
r() { [ -f $4.json ] && return; for a in 1 2 3; do echo "$4 start $(date +%d.%H:%M)" >> dca24.log; python -u cdmft_dca.py $1 $2 $3 $4.json 8 $5.json >> $4.out 2>&1 < /dev/null; [ -f $4.json ] && break; sleep 20; done; echo "$4 $(date +%d.%H:%M) $(tail -1 $4.out)" >> dca24.log; }
r -0.19 0.18 0.125 dca_hg_b24 dca16_hg; r -0.2 0 0.125 dca_xu_b24 dca16_xu; r 0 0 0.125 dca_wa_b24 dca16_wa; date > dca24.done
