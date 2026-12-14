# Raspberry Pi measurements

These runs used a Raspberry Pi 5 with a Broadcom BCM2712 and the original 20-layer, 1,792-channel TinyLLM checkpoint. The main question was how much work one CPU thread could do when several prompts reused the same weights.

## Native C++ results

| Prompts | Threads | Total tok/s | Tok/s per stream | First token (ms) | Decode only (tok/s) | Peak RSS (MiB) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 1 | **109.55** | 109.55 | 60.43 | 133.87 | 106.11 |
| 1 | 2 | 101.27 | 101.27 | 64.80 | 123.74 | 105.61 |
| 1 | 4 | 84.09 | 84.09 | 78.36 | 103.03 | 106.11 |
| 4 | 1 | **235.61** | 58.90 | 223.34 | 397.11 | 110.55 |
| 4 | 2 | 222.97 | 55.74 | 237.11 | 367.78 | 109.67 |
| 4 | 4 | 186.22 | 46.55 | 289.82 | 309.56 | 109.11 |

[Download the six measurements and round times](pi5-native.csv). The CSV preserves the precision printed by the benchmark. Rates use unrounded internal timers.

**For interactive use**, one thread and one stream gave the fastest first token. **For throughput**, one thread serving four prompts delivered 2.15× as many tokens per second in total. Each stream ran more slowly and waited longer for its first token. The engine prefills the prompts in turn and decodes them together.

The [projection kernel](../native/engine.h) loads a 64-byte weight tile once and applies it to each input. A separate [worker pool](../native/workers.h) can divide output rows across threads. Adding threads reduced throughput in this test. The timing data alone cannot distinguish synchronization overhead from memory bandwidth constraints.

## Reproduce the native run

1. Follow the [Pi build and transfer guide](../native/README.md) using a full-size FP16 bundle.
2. Change into the directory with `tinyllm`, `tinyllm.bin` and `reference.bin` on the Pi.
3. Run the script below. Use the same model, clock settings, cooling and background workload across comparisons.

```bash
uname -m
lscpu
if command -v vcgencmd >/dev/null; then vcgencmd get_throttled; fi
bash bench.sh
grep '^batch=' benchmark-*.log
```

For one configuration, run `./tinyllm --bench --batch 1 --threads 1 --tokens 32 --repeats 3`. A repeatable longer decode experiment could use `--tokens 256`. A longer answer also increases the amount of cached attention history, so report that separately.

### Timing protocol

- [Eight fixed questions](../native/main.cpp) use the system prompt “You are a helpful assistant. Give short, clear answers.” The same text appears in the [Python comparison](../pi_compare_chat.py) and [prompt list](../real_head_bench.py).
- Each process warms up, then runs three rounds. Each round counts 8 × 32 = 256 greedy decisions. The timer includes prefill and token selection. It excludes loading, text encoding and printing.
- A stop marker ends the displayed reply. The benchmark continues making decisions up to the fixed budget, so the numbers describe fixed work. Regular chat stops at the first end marker.
- Total throughput is 256 divided by the median round duration. Per-stream throughput divides that rate by batch size. Decode-only throughput counts the remaining 248 decisions after each stream's first token and excludes time through that first decision.
- First-token latency uses the median across groups of prompts in all three rounds. Peak RSS is the Linux process high-water mark, including resident pages of the memory-mapped model.
- Each full 1,024-token FP32 KV cache stores 20 MiB. Short requests touch only part of it. The observed 4.44 MiB increase from one to four streams on one thread does not predict memory use with four full windows.

### Correctness and limitations

The Pi run passed the archive checksums. Minimum logit cosine similarity to the quantized PyTorch reference was **0.99785935** across seven positions. Four independent KV caches produced bitwise-identical logits to their corresponding sequential runs in the check. All eight displayed replies matched across the six native benchmark settings.

The comparison to Python uses a different quantization scheme. Answers can change. For instance, the native checkpoint repeated the counting prompt and failed to supply the expected color of a ripe banana. The reference check tests numerical implementation, while conversational quality needs its own evaluation.

The recorded log did not include sustained clock speeds, temperatures or a long-context workload. It gives results for one board and checkpoint. The public repository includes the recipe and run data. A freshly trained model can have different weights and tokenization.

## How the runtime evolved

These are separate experiments with eight prompts, 32 decisions per prompt and a single inference thread. They show the engineering progression. Use the paired comparisons for isolating individual changes.

| Implementation | Aggregate tok/s including prefill | What changed |
| --- | ---: | --- |
| PyTorch dynamic INT8 | 20.12 | CPU quantization of transformer projections |
| SDOT head and fused gate/up | 34.11 | Shared activation quantization for both SwiGLU inputs |
| Fused feed-forward | 34.76 | Included the down projection in native decode |
| Fused QKV | 42.95 | Combined three dynamic INT8 attention projections |
| Same Python path in the width experiment | 43.48 | Original 1,792-channel baseline |
| Native C++20 | 109.55 | Tiled INT8 projections, native attention, batched prefill and greedy decoding |

The C++ result was **2.52×** the 43.48 tok/s Python baseline. Peak process RSS was 1,194.20 MiB for the Python width test and 106.11 MiB for the native one-stream test. Both include their loaders and runtime allocations. The Python test quantizes and packs a floating-point bundle at startup. The native process maps already packed weights. File size and steady-state memory are separate measurements.

An earlier FP32 test reached 4.79 tok/s using one repeated question and 64 tokens. Its protocol differs from the eight-prompt test. The Pi 3B reached 2.21 tok/s in a separate one-thread PyTorch INT8 test. Its CPU cannot execute the Pi 5 SDOT binary.

### Output projection

The [synthetic microbenchmark](BCM2712.md) checks integer arithmetic. [real_head_bench.py](../real_head_bench.py) instead recorded 231 real activations once and replayed them through each output head. The table gives median projection latency across six sweeps, with forbidden token IDs masked for greedy comparisons.

| Output head | Threads | ms/projection | Greedy decisions matching FP32 |
| --- | ---: | ---: | ---: |
| FP32 | 4 | 21.764 | 231/231 |
| SDOT INT4 | 1 | 0.559 | 196/231 (84.85%) |
| SDOT INT8 | 1 | 0.937 | 229/231 (99.13%) |

The INT8 head preserved 33 more greedy decisions than INT4 at a cost of about 0.38 ms per projection. That trade-off favored INT8 for this checkpoint. A later change fused the output scaling pass and preserved all 4,194,304 checked logits bit for bit. The measured end-to-end rates of 22.19 and 22.17 tok/s were essentially unchanged.

### Width experiment

Before the full C++ port, reducing the SwiGLU width from 1,792 to 1,536 without retraining increased throughput from 43.48 to 45.47 tok/s, a 4.6% gain. Peak RSS dropped to 1,106.31 MiB. Replies changed and some became more repetitive. We kept the original width for native inference. This was a pruning experiment with no subsequent fine-tuning.

## Reproduce the older Python experiments

The standalone Pi runtime above is sufficient for native inference. The following experiments require a separate CPU PyTorch environment on the board. From the repository root, supply the FP16 bundle produced by the [training guide](../docs/training.md) and a C++ compiler. Use CPU-only PyTorch wheels on the Pi.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install "torch>=2.6,<3" --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e .
g++ -O3 -std=c++17 -mcpu=cortex-a76+dotprod -shared -fPIC tinyllm/sdot_head.cpp -o tinyllm/sdot_head.so
g++ -O3 -std=c++17 -mcpu=cortex-a76+dotprod -shared -fPIC -fopenmp tinyllm/gate_up.cpp -o tinyllm/gate_up.so
python real_head_bench.py --model artifacts/chat-fp16 --threads 4 --repeats 6
python pi_compare_chat.py --model artifacts/chat-fp16 --threads 1 --qkv --repeats 6
python pi_concurrent.py --model artifacts/chat-fp16 --workers 1 2 4 --layouts separate shared
```

Replace `--qkv` with `--full-sdot`, `--gate-up` or `--feed-forward` for earlier paired comparisons. The Python concurrency script compares distinct worker processes against threads sharing one model and reports proportional set size (PSS). PSS and the native peak RSS field measure different things.

For the optional width comparison, run `python prune_1536.py --source .` on the training host with the original SFT checkpoint, tokenizer and prepared shards. Copy the resulting FP16 bundle to the same path on the Pi 5. Use the compiled Python kernels above and run

```bash
python -m benchmarks.compare_widths pi5 --original artifacts/chat-fp16 --pruned artifacts/pruned-1536/fp16
```

For the Pi 3B, use a 64-bit OS and a **PyTorch INT8** export. From the repository root with the CPU dependencies available, run `python -m benchmarks.pi3_generate --model artifacts/chat-int8`. Skip the SDOT compilation steps on that board.
