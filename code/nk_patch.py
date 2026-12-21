"""Runtime workaround (no change to the installed env): NetKet 3.20.3 + JAX 0.8.0 fail inside shard_map (chunked
evaluation) because a scan carry init in the jax fermion operator is not 'varying' over the sample axis.
Make the sign/zero carries derive from the configuration so their varying-axes type matches."""
import inspect

import netket.operator._fermion2nd.jax as fj

_src = inspect.getsource(fj)
_old = "(x_final, sgn, zero), _ = jax.lax.scan(f, init, xs, unroll=unroll)"
assert _old in _src
_new = ("_x0, _s0, _z0 = init\n"
        "    _r = jax.lax.reduce_xor(_x0 & 0, (_x0.ndim - 1,))\n"
        "    init = (_x0, _s0 ^ _r, _z0 | _r)\n"
        "    " + _old)
exec(compile(_src.replace(_old, _new), fj.__file__, "exec"), fj.__dict__)
