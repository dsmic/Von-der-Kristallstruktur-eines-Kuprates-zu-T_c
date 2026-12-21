#!/bin/bash
# Wannier90 one-band window scan on the same amn/mmn/eig (w1). Args: label outer_min outer_max froz_min froz_max (eV rel. E_F)
EF=10.4058
d=scan_$1; mkdir -p $d; cd $d
for f in amn mmn eig nnkp; do ln -sf ../w1/hg1201.$f .; done
python3 - "$2" "$3" "$4" "$5" <<PY
import sys
ef=$EF; a=[float(x) for x in sys.argv[1:]]
s=open('../w1/hg1201.win').read()
for key,val in zip(['dis_win_min','dis_win_max','dis_froz_min','dis_froz_max'],a):
    import re; s=re.sub(rf'{key} = [-\d.]+', f'{key} = {ef+val:.4f}', s)
open('hg1201.win','w').write(s)
PY
~/anaconda3/envs/dft/bin/wannier90.x hg1201 >/dev/null 2>&1
spread=$(grep "Omega Total" hg1201.wout | tail -n 1 | awk '{print $NF}')
cd ..; ~/anaconda3/envs/dft/bin/python hr_params.py $d/hg1201_hr.dat "$1 outer[$2,$3] froz[$4,$5] spread=$spread"
