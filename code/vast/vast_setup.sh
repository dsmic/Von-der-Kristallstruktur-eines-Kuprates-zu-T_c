#!/bin/bash
# vast (slow net): venv with box versions, pip retries; setup.done ONLY if jax/netket import works (else setup.failed).
cd /workspace/ahm
# PKGS="numba scipy" bash vast_setup.sh: other packages than the default flax/optax/netket (e.g. cdmft_gpu.py), rest unchanged.
PKGS=${PKGS:-flax==0.10.6 optax==0.2.6 netket==3.20.3}
[ -d /workspace/venv ] || python3 -m venv /workspace/venv 2>/dev/null || { apt-get update -qq && apt-get install -y -qq python3-venv >/dev/null; python3 -m venv /workspace/venv; }
source env.sh
# image CUDA (user filters for CUDA 12 or 13 images): use it via jax[cudaXX_local] (~0.3 GB instead of ~3 GB pip CUDA)
if [ -z "$JAXPKG" ]; then
  cv=$(ls -d /usr/local/cuda-1[23]* 2>/dev/null | sed -n 's#.*/cuda-\(1[23]\).*#\1#p' | sort -r | head -1)
  if [ -n "$cv" ] && ldconfig -p | grep -q libcudnn.so; then JAXPKG="jax[cuda${cv}_local]==0.8.0"; else JAXPKG="jax[cuda12]==0.8.0"; fi
fi
echo "JAXPKG=$JAXPKG"
a=$(awk '/eth0/{print $2}' /proc/net/dev); t0=$(date +%s.%N)
timeout 20 pip download -q --no-deps --no-cache-dir -d /tmp/netcheck "jaxlib==0.8.0" >/dev/null 2>&1; rm -rf /tmp/netcheck
b=$(awk '/eth0/{print $2}' /proc/net/dev); t1=$(date +%s.%N)
echo "net check: $(echo "($b - $a) / ($t1 - $t0) / 1000" | bc) kB/s (PyPI jaxlib, max 20 s)"
for t in 1 2 3; do
  pip install -q --no-cache-dir --timeout 120 --retries 10 "numpy==2.3.*" "${JAXPKG:-jax[cuda12]==0.8.0}" $PKGS && break
  echo "pip attempt $t failed $(date -u)"; sleep 30
done
if python -c "import jax, sys, importlib; assert jax.default_backend() == 'gpu'; print(jax.devices(), jax.__version__, *[(m, importlib.import_module(m).__version__) for m in sys.argv[1:]])" numpy $(echo $PKGS | sed 's/==[^ ]*//g'); then
  python gpubench.py > gpubench.out 2>&1; date > setup.done
else date > setup.failed; fi
