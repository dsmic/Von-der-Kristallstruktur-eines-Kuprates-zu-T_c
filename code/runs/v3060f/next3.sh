#!/bin/bash
# vast RTX 3060 (v3060f), third queue, 26.12.2026: Wang et al. t' -0.3, t'' 0.2 at doping 0.16 with 24 bath spin orbitals and the bath fit of the paper (equal weights, beta 100 pi, frequencies up to 7.5 t). With our weights
# (1/sqrt(w), up to 2 t) the pairing dies out at this point, with 16 bath orbitals the fit of the paper keeps it (data/cdmft/wfit). Strict limit: a slowly dying pairing looks converged at 1e-3.
cd /workspace/ahm; rm -f pulled; source env.sh; export XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_PLATFORMS=cuda BETA=314.159 WP=0 WC=7.5 TOL=2e-4
r() { [ -f $4.json ] && return; for a in 1 2 3; do echo "$4 start $(date +%d.%H:%M)" >> cdmft24.log; python -u cdmft_gpu.py $1 $2 $3 $4.json 8 $5.json >> $4.out 2>&1 < /dev/null; [ -f $4.json ] && break; sleep 20; done; echo "$4 $(date +%d.%H:%M) $(tail -1 $4.out)" >> cdmft24.log; }
r -0.3 0.2 0.16 wb_160_b24w wb_125_b24f
# Hg and Xu at doping 0.125 with the same fit, from the results with our weights: how much do the two 24-orbital values depend on the fit?
r -0.19 0.18 0.125 hg_125_b24w hg_125_b24; r -0.2 0 0.125 xu_125_b24w xu_125_b24; date > cdmft24c.done
