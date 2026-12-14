#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p results
flags=(-O3 -std=c++17 -mcpu=cortex-a76+dotprod -shared -fPIC)
g++ "${flags[@]}" tinyllm/sdot_head.cpp -o tinyllm/sdot_head.so
g++ "${flags[@]}" -fopenmp tinyllm/gate_up.cpp -o tinyllm/gate_up.so
for threads in 1 2 4; do
  OMP_NUM_THREADS=$threads OMP_DYNAMIC=FALSE .venv/bin/python pi_compare_chat.py \
    --gate-up --model "${1:-model}" --threads "$threads" --tokens 32 --repeats 4 \
    | tee "results/gate-up-${threads}t.json"
done
.venv/bin/python - <<'PY'
import json
from pathlib import Path
print("Threads    Stock tok/s    Fused tok/s    Speedup    Identical replies")
for n in (1, 2, 4):
    r = json.loads(Path(f"results/gate-up-{n}t.json").read_text())
    rates = r["tokens_per_second_including_prefill"]
    matches = sum(pair["same_reply_tokens"] for pair in r["replies"])
    print(f"{n:7} {rates['stock_gate_up']:14.2f} {rates['sdot_gate_up']:14.2f}"
          f" {r['speedup']:9.3f}x {matches:7}/{len(r['replies'])}")
PY
