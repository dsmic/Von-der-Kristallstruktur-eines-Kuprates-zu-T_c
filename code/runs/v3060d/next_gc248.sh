#!/bin/bash
# vast RTX 3060 no. 2, 23.12.2026: 24x8 stiffness without number projection, two rounds over the four points (instead of the projected round 2, skipped with no248)
rm -f pulled
source env.sh; export XLA_PYTHON_CLIENT_PREALLOCATE=false VAFQMC_QR=2 JAX_PLATFORMS=cuda DRV=vafqmc_par_s.py
bash gc_rho.sh 8 2 7300
echo "gc248 done $(date -u)" >> job.log
