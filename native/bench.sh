#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
if [[ $(uname -m) != aarch64 ]] || ! grep -qw asimddp /proc/cpuinfo; then
  echo 'This binary requires 64-bit Arm Linux with dot product support.' >&2
  exit 1
fi
exec > >(tee "benchmark-$(date +%Y%m%d-%H%M%S).log") 2>&1
if [[ -f SHA256SUMS ]]; then
    sha256sum -c SHA256SUMS
fi
./tinyllm --check --threads 4
for pair in "1 1" "1 2" "1 4" "4 1" "4 2" "4 4"; do
    read -r batch threads <<< "$pair"
    echo "Testing batch $batch with $threads thread(s)"
    ./tinyllm --bench --batch "$batch" --threads "$threads" --tokens 32 --repeats 3
done
