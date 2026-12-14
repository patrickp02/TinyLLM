#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
if [[ ! -d benchmarks && -f ../tinyllm/__init__.py ]]; then cd ..; fi
model=${1:-model}
if [[ $(uname -m) != aarch64 ]]; then
  echo 'Use 64-bit Raspberry Pi OS on the Pi 5.' >&2
  exit 1
fi
mkdir -p results
log=$(mktemp results/run-XXXXXXXX.log)
exec > >(tee "$log") 2>&1
echo "Saving measurements to $log"
date -Is
lscpu
if command -v vcgencmd >/dev/null; then vcgencmd get_throttled; fi
g++ -O3 -std=c++17 -mcpu=cortex-a76+dotprod benchmarks/bcm2712_head.cpp -o results/bcm2712_head
taskset -c 2 results/bcm2712_head 80
python3 -m venv .venv
export PIP_CONFIG_FILE=/dev/null PIP_NO_CACHE_DIR=1
unset PIP_EXTRA_INDEX_URL PIP_FIND_LINKS
if ! .venv/bin/python -c 'import torch; assert (2, 6) <= tuple(map(int, torch.__version__.split(".")[:2])) < (3, 0); torch.ones(1, device="cpu")' 2>/dev/null; then
  .venv/bin/python -m pip install --index-url https://pypi.org/simple --only-binary=:all: --upgrade pip
  .venv/bin/python -m pip install --index-url https://pypi.org/simple --only-binary=:all: 'typing_extensions>=4.10'
  .venv/bin/python -m pip install --only-binary=:all: --index-url https://download.pytorch.org/whl/cpu 'torch==2.14.1+cpu'
fi
.venv/bin/python -m pip install --only-binary=:all: 'tokenizers>=0.21,<1' 'numpy>=1.26,<3'
.venv/bin/python -c 'import torch; print("PyTorch", torch.__version__, "quantization engines", torch.backends.quantized.supported_engines)'
for threads in 1 4; do
  echo "FP32 full model, $threads thread(s)"
  .venv/bin/python -m tinyllm.benchmark --model "$model" --threads "$threads" --tokens 64 --repeats 3
done
echo "Dynamic INT8 transformer linears, 4 threads"
.venv/bin/python -m tinyllm.benchmark --model "$model" --threads 4 --tokens 64 --repeats 3 --int8
if command -v vcgencmd >/dev/null; then vcgencmd get_throttled; fi
