#!/bin/bash
# Test a (Schalen-/Randbedingungs-Bias von rho) + Test c (Struktur, Spinparitaet) auf der Box, nach qp9.done.
# 12x6 Hg: PBC 31+31 (n 0.861) gegen APBC-x 30+30 (n 0.833, Luecke 0.42). rho_slope = J/(4NA) aus <dH/dA_x> bei A = 0.05,
# gleiches Protokoll fuer beide (ns 2048, 200 it decay 100, neval 65536 + --current). Vergleich spaeter mit 16x8 PBC 53+53 (n 0.828, 5090).
source ~/anaconda3/etc/profile.d/conda.sh; conda activate NetKet; cd ~/tmp/ahm_nqs
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.95
until test -f qp9.done; do sleep 120; done
PI=3.141592653589793
HG="--tp -0.19 --tpp 0.18 --cy --dw 0.8 --d 32 --layers 4 --heads 4"
# c) Samples fuer Strukturfaktoren und Spinflip F (12x6 Produktionszustand)
python nqs_sbp.py 12 6 31 31 8 0 th126sd --init th126_A0c_cy2.mpack $HG --chains 256 --ns 2048 --symdump 16384 > th126_symdump.out 2>&1
M="$HG --ns 2048 --chains 1024 --neval 65536 --evalpart 16384 --every 25 --current --dir x"
tr2() { tag=$1; pos="$2"; shift 2; python nqs_sbp.py $pos $tag $M --chunk 64 --chunkbwd 256 "$@" > $tag.out 2>&1
  if [ ! -f $tag.json ]; then mv $tag.out ${tag}_fail1.out
    python nqs_sbp.py $pos $tag $M --chunk 16 --chunkbwd 128 "$@" > $tag.out 2>&1; fi; }
tr2 tx126_A0    "12 6 30 30 8 0"    --phx $PI --init th126_A0c_cy2.mpack --iters 400 --decay 150
tr2 tx126_x0.05 "12 6 30 30 8 0.05" --phx $PI --init tx126_A0.mpack --iters 200 --decay 100
tr2 th126_x0.05 "12 6 31 31 8 0.05" --init th126_A0c_cy2.mpack --iters 200 --decay 100
touch test1.done
