"""Start parameters for another number of layers: python init_layers.py in.pkl out_prefix n1 n2 ...  -> out_prefix<n>.pkl with the same mean-field and propagator parameters,
equal time steps (w = 0). Canonical homogeneous --mf states. Used for the stiffness against the projection time tau (runs/v3060d/next_tau.sh)."""
import pickle, sys
import numpy as np
p = {k: np.asarray(v, dtype=float) for k, v in pickle.load(open(sys.argv[1], "rb")).items()}
for n in map(int, sys.argv[3:]):
    pickle.dump(dict(p, w=np.zeros(n)), open(f"{sys.argv[2]}{n}.pkl", "wb"))
print({k: np.round(v, 3).tolist() for k, v in p.items()})
