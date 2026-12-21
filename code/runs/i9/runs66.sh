#!/bin/bash
ROOT="$(cd "$(dirname "$0")/../../.." && pwd)"   # project root (from the script location)
# 4x4 6+6 U=8 A=0 (i9 CPU): Test der Schalenerklärung. Kern 5+5 voll, 1 Paar (1up1dn) in 6-facher Schale.
# Vorhersage: bei K=0 ist jeder 1up1dn-Schalenzustand ein Paarzustand -> Paarprodukt sollte ED gut treffen (anders als 7+7).
# Einstellungen wie s77_dw (runsym2.sh), aber Fermi-Saat.
cd $ROOT/data/nqs/i9
export JAX_PLATFORMS=cpu
S="--d 32 --layers 4 --heads 4 --ns 2048 --chains 1024 --neval 32768 --evalpart 16384 --every 50 --iters 1000 --decay 300"
$HOME/anaconda3/envs/NetKet/bin/python ../../../code/nqs_sbp.py 4 4 6 6 8 0 s66_A0 $S > s66_A0.out 2>&1
touch s66.done
