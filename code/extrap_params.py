"""Linear extrapolation of canonical --mf parameters in the projection time: python extrap_params.py a.pkl ta b.pkl tb t n out.pkl (n layers, equal steps). For projection times
whose sign is too small for training (runs/v3060d/next_tau.sh)."""
import pickle, sys
import numpy as np
fa, ta, fb, tb, t, n, out = sys.argv[1], *map(str, sys.argv[2:]); ta, tb, t = float(ta), float(tb), float(t)
a, b = ({k: np.asarray(v, dtype=float) for k, v in pickle.load(open(f, "rb")).items()} for f in (fa, fb))
p = {k: a[k] + (b[k] - a[k]) * (t - ta) / (tb - ta) for k in a if k != "w"}; p["w"] = np.zeros(int(n)); pickle.dump(p, open(out, "wb"))
print({k: np.round(v, 3).tolist() for k, v in p.items()})
