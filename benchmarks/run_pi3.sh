#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
if [[ -f ../tinyllm/__init__.py && ! -d tinyllm ]]; then cd ..; fi
exec > >(tee pi3-run.log) 2>&1
free -h
df -h .
if [[ $(uname -m) != aarch64 || $(getconf LONG_BIT) != 64 ]]; then
  echo "This PyTorch package needs a 64-bit Raspberry Pi OS userland."
  exit 1
fi
python3 -m venv .venv
py=.venv/bin/python
export PIP_CONFIG_FILE=/dev/null PIP_NO_CACHE_DIR=1
unset PIP_EXTRA_INDEX_URL PIP_FIND_LINKS
"$py" -m pip install --only-binary=:all: --index-url https://pypi.org/simple --upgrade pip
"$py" -m pip install --only-binary=:all: --index-url https://pypi.org/simple 'typing_extensions>=4.10' 'numpy>=1.26,<3' 'tokenizers>=0.22,<1'
"$py" -m pip install --only-binary=:all: --index-url https://download.pytorch.org/whl/cpu 'torch==2.8.0+cpu'
"$py" -c 'import torch; print("Torch", torch.__version__, "engines", torch.backends.quantized.supported_engines, flush=True)'
if [[ -f benchmarks/pi3_generate.py ]]; then
  "$py" -u -m benchmarks.pi3_generate --model "${1:-model}"
else
  "$py" -u pi3_generate.py --model "${1:-model}"
fi
