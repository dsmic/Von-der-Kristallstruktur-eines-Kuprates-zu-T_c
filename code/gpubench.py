import time, jax, jax.numpy as jnp
def tm(f, *x, k=10):
    f(*x).block_until_ready(); t = time.time()
    for _ in range(k): r = f(*x)
    r.block_until_ready(); return (time.time() - t) / k
for n in (2048, 4096, 8192):
    a = jax.random.normal(jax.random.PRNGKey(0), (n, n), jnp.float32)
    mm = jax.jit(lambda x: x @ x)
    t = tm(mm, a); print(f"matmul f32 {n}: {2 * n**3 / t / 1e12:.2f} TFLOPS", flush=True)
jax.config.update("jax_enable_x64", True)   # else float64 silently becomes float32
for n in (2048, 4096):
    a = jax.random.normal(jax.random.PRNGKey(0), (n, n), jnp.float64)
    t = tm(jax.jit(lambda x: x @ x), a, k=3); print(f"matmul f64 {n}: {2 * n**3 / t / 1e9:.1f} GFLOPS", flush=True)
b = jnp.ones(256 * 1024 * 1024 // 4 * 4, jnp.float32)   # 1 GiB
t = tm(jax.jit(lambda x: x * 1.0001 + 1.0), b); print(f"stream (read+write 2 GiB): {2 * b.nbytes / t / 1e9:.0f} GB/s", flush=True)
