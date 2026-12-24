#!/bin/bash
# box (GTX 1070 Ti), night 23./24.12.2026: stiffness against the projection time (tau_common.sh): 8x8, 28+28, antiperiodic in x and y, Xu hoppings, tau 0.25 ... 0.75 (1.0
# as the very last run), then 12x12, 63+63, periodic, Hg hoppings (t' -0.19, t'' 0.18; better sign). Starts when the 4x4 NQS runs (~/tmp/hg44) are finished.
cd ~/tmp/tau; while [ ! -f ~/tmp/hg44/hg44.done ]; do sleep 60; done
export XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_MEM_FRACTION=0.95 VAFQMC_QR=2 JAX_PLATFORMS=cuda; D=.; PY=${PY:-python}; LOG=tau.log; source ./tau_common.sh
E8="8 8 28 28 8.0 --tp -0.2 --apbcx --apbcy"; H="12 12 63 63 8.0 --tp -0.19 --tpp 0.18"
for v in "025 3 0.25 250 4 400" "050 4 0.5 250 4 600" "075 6 0.75 250 8 1000"; do set -- $v; tr t8x$1 "$E8" ix $2 $3 $4 $5 83$1; ev t8x$1 "$E8" $D/t8x$1.pkl $2 $3 $6 84$1; done
for v in "025 3 0.25 250 4 150" "050 4 0.5 250 4 250" "075 6 0.75 200 4 300" "100 8 1.0 200 8 400"; do set -- $v; tr th$1 "$H" ih $2 $3 $4 $5 85$1; ev th$1 "$H" $D/th$1.pkl $2 $3 $6 86$1; done
tr t8x100 "$E8" ix 8 1.0 150 8 83100; ev t8x100 "$E8" $D/t8x100.pkl 8 1.0 1500 84100     # last: the sign may be too small (0.17 at tau 0.75 before training)
date > tau.done
