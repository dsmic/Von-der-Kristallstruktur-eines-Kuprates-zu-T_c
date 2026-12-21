#!/bin/bash
ROOT="$(cd "$(dirname "$0")/../../.." && pwd)"   # project root (from the script location)
# i9-CPU nach s77c.done: Test c / F-Messung am 16x8-Produktionszustand fh168_A0 (Samples fuer Strukturfaktoren, Mx, Spinflip).
cd $ROOT/data/nqs/i9
until test -f s77c.done; do sleep 120; done
export JAX_PLATFORMS=cpu
PI=3.141592653589793
$HOME/anaconda3/envs/NetKet/bin/python ../../../code/nqs_sbp.py 16 8 54 54 8 0 fh168sd --init ../rh168/ascan/final/fh168_A0.mpack \
  --phy $PI --tp -0.19 --tpp 0.18 --cy --dw 0.8 --d 32 --layers 4 --heads 4 --chains 256 --ns 2048 --symdump 16384 > fh168_symdump.out 2>&1
touch i9b.done
