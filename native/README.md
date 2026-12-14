# TinyLLM on Raspberry Pi 5

This standalone C++20 runtime targets the BCM2712 Cortex-A76 cores on 64-bit
Linux. The packaged executable uses NEON with signed INT8 dot products (SDOT).
It requires no Python, PyTorch or GPU libraries at runtime. A Pi 3B lacks SDOT
and can use the repository's PyTorch INT8 benchmark instead.

## Build from the repository

If you already have `tinyllm-native-pi5.tar.gz`, skip to **Run the kit**.
The Git repository contains the source. Produce the full-sized FP16 bundle
with the training guide in `docs/training.md`. The miniature smoke model
and the PyTorch dynamic INT8 bundle are incompatible with this converter.

Run these commands in the repository root on the development machine with
the Python training environment and Zig 0.13 installed.

```bash
python -m native.export --model artifacts/chat-fp16
zig c++ -std=c++20 -target aarch64-linux-musl -mcpu=cortex_a76+dotprod -O3 -ffp-contract=off -s -static -pthread -o artifacts/pi-native/tinyllm native/main.cpp
python -m native.package
scp tinyllm-native-pi5.tar.gz pi@raspberrypi.local:~/
```

Replace `pi@raspberrypi.local` with your Pi's username and hostname.
The exporter writes `tinyllm.bin` (model plus tokenizer) and `reference.bin`
(a short numerical test) in `artifacts/pi-native/`. The package builder
adds the executable, source, script and SHA-256 checksums.

### Build directly on the Pi without Zig

Run the Python export above on the development machine. From the repository
root, copy just the model, reference and native sources to the Pi.

```bash
ssh pi@raspberrypi.local 'mkdir -p ~/tinyllm-native-pi5'
scp artifacts/pi-native/*.bin native/*.h native/main.cpp native/bench.sh pi@raspberrypi.local:~/tinyllm-native-pi5/
```

Then run the following on the Pi with a C++20 compiler. This path creates a
local executable without an archive, so you can skip extraction.

```bash
cd ~/tinyllm-native-pi5
g++ -O3 -std=c++20 -mcpu=cortex-a76+dotprod -ffp-contract=off -pthread main.cpp -o tinyllm
bash bench.sh
./tinyllm --threads 1 --max-new-tokens 64
```

## Run the kit

On a 64-bit Pi 5, start in the directory containing the transferred archive.

```bash
tar -xzf tinyllm-native-pi5.tar.gz
cd tinyllm-native-pi5
bash bench.sh
./tinyllm --threads 1 --max-new-tokens 64
```

Chat streams tokens. Type `/reset` to clear the chat or `/quit` to exit.
The 1,024-token window includes the system message, history, new question and
reserved reply space. The runtime drops the oldest complete turns as needed
and reuses cached history until it must rebuild the window.

For a single greedy reply or a batch of two or four independent questions, use

```bash
./tinyllm --temperature 0 --tokens 48 --prompt "Tell me a short story."
./tinyllm --threads 4 --temperature 0 --tokens 32 \
  --prompt "How are you today?" --prompt "What color is a ripe banana?" \
  --prompt "Count from one to ten." --prompt "How do I make scrambled eggs?"
```

Multiple prompts share one read-only model and each has a separate KV cache.
Batch replies print together after generation. The threads split output rows
across cores. Each 64-byte tile of four rows by 16 columns supplies all streams.
Batch size and CPU thread count are independent.

## Read the benchmark

`bench.sh` checks the archive contents, compares logits with a quantized
PyTorch reference and checks batched logits against sequential logits. It runs
the same eight questions with the same system prompt as `pi_compare_chat.py`,
with one or four simultaneous prompts and 1, 2 or 4 CPU threads. Each trial
includes prefill and exactly 32 greedy token decisions per prompt. Timing
continues after an end marker while displayed replies stop at that marker.
Model loading, tokenization and terminal output are outside the timed region.
The script saves a timestamped log. To show only the summary lines, run

```bash
grep '^batch=' benchmark-*.log
```

| Field | Interpretation |
| --- | --- |
| `aggregate_tok_s` | 256 decisions divided by the median time of three rounds, including prefill |
| `per_stream_tok_s` | Aggregate rate divided by the number of simultaneous prompts |
| `median_first_token_ms` | Median time from starting the batch through its first token per stream |
| `decode_only_tok_s` | Aggregate throughput after the first decision per stream |
| `peak_rss_mib` | Peak resident memory for this process, including resident mapped weights |

Use the `batch=1 threads=1` aggregate rate to compare with the earlier
single-thread Python benchmark. To repeat a specific configuration, run

```bash
./tinyllm --bench --batch 4 --threads 2 --tokens 32 --repeats 5
```

## Model and numerical checks

The export keeps the trained 20-layer model with 640 hidden units, 1,792
SwiGLU channels, ten query heads and two KV heads. It uses symmetric INT8
weights per output row and INT8 activations per token in all linear layers.
The FP32 embedding, RMSNorm, attention and KV cache preserve floating-point
state. Each full cache holds 20 MiB. Different quantization and rounding can
change replies compared with the Python runtime. The reference check measures
numerical agreement on one short prompt. Review the printed answers separately
to assess conversational quality.

To compile another executable on a Pi 5 with a C++20 compiler, run these
commands next to the extracted files. The original binary remains available.

```bash
g++ -O3 -std=c++20 -mcpu=cortex-a76+dotprod -ffp-contract=off -pthread main.cpp -o tinyllm-local
./tinyllm-local --check --threads 4
```

Run `--check` in the directory containing both binary files. It verifies the
tokenization of a short prompt, requires cosine similarity above 0.98 for each
position against the quantized PyTorch reference and compares four batched
outputs with their sequential counterparts byte for byte.
