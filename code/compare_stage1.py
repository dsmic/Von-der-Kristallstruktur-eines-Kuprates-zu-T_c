"""Stage 1: SmoQyDQMC (4x2, U=-4, mu=-0.5) vs ED (data/ed_4x2.jsonl)."""
import glob
import json
import re
import sys

sys.path.insert(0, "code")
from smoqy_read import observables  # noqa: E402

ed = [json.loads(l) for l in open("data/ed_4x2.jsonl")]
ed = {(r["U"], r["beta"]): r for r in ed}
keys = ["n", "docc", "kin_x", "Ps", "chi_s", "LamL", "LamT", "rho_s"]
lines = []
for folder in sorted(glob.glob("data/stage1/ahm_*")):
    m = re.search(r"U(-?[\d.]+)_mu(-?[\d.]+)_L4x2_b([\d.]+)_dt([\d.]+)", folder)
    U, mu, b, dt = map(float, m.groups())
    o = observables(folder)
    r = ed[(U, b)]
    lines.append(f"\nbeta={b}  dtau={dt}   (sign={o['sgn'][0]:.3f})")
    lines.append(f"  {'obs':6s} {'DQMC':>12s} {'err':>9s} {'ED':>10s} {'diff/err':>9s}")
    for k in keys:
        v, e = o[k]
        d = (v - r[k]) / e if e > 0 else float("nan")
        lines.append(f"  {k:6s} {v:12.6f} {e:9.6f} {r[k]:10.6f} {d:9.2f}")
txt = "\n".join(lines)
print(txt)
open("data/stage1/compare.txt", "w").write(txt + "\n")
