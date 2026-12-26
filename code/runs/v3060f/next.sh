#!/bin/bash
# vast RTX 3060 (v3060f), 25.12.2026: cluster DMFT with 24 bath spin orbitals on the GPU (cdmft_gpu.py), doping 0.125, each point started from the converged result with 16 (data/cdmft/*_125.json):
# Wang et al. (t' -0.3, t'' 0.2), Hg hoppings, Xu point, Wang et al. (t' = 0). An interrupted point continues from its .ckpt.
cd /workspace/ahm; rm -f pulled; source env.sh; export XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_PLATFORMS=cuda
r() { [ -f $4_b24.json ] && return; for a in 1 2 3; do echo "$4_b24 start $(date +%d.%H:%M)" >> cdmft24.log; python -u cdmft_gpu.py $1 $2 $3 $4_b24.json 8 $4.json >> $4_b24.out 2>&1 < /dev/null; [ -f $4_b24.json ] && break; sleep 20; done; echo "$4_b24 $(date +%d.%H:%M) $(tail -1 $4_b24.out)" >> cdmft24.log; }
r -0.3 0.2 0.125 wb_125; r -0.19 0.18 0.125 hg_125; r -0.2 0 0.125 xu_125; r 0 0 0.125 wa_125; date > cdmft24.done
