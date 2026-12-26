#!/bin/bash
# venv for cdmft_gpu.py: jax with the CUDA 13 of the image, numba, scipy; setup.done only if the GPU works
cd /workspace/ahm; [ -d /workspace/venv ] || python3 -m venv /workspace/venv 2>/dev/null || { apt-get update -qq && apt-get install -y -qq python3-venv >/dev/null; python3 -m venv /workspace/venv; }
source env.sh
for t in 1 2 3; do pip install -q --no-cache-dir --timeout 120 --retries 10 "numpy==2.3.*" "jax[cuda13_local]==0.8.0" numba scipy && break; sleep 30; done
python -c "import jax, numba, scipy; print(jax.devices(), jax.__version__, numba.__version__); assert jax.default_backend() == 'gpu'" && date > setup.done || date > setup.failed
