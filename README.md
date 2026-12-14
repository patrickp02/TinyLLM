# TinyLLM

TinyLLM is a **98,985,600-parameter language model** built from scratch in PyTorch with a standalone C++20 inference engine for Raspberry Pi 5. The project follows the same model from byte-level tokenizer training through supervised fine-tuning and INT8 inference on the Broadcom BCM2712.

On a Pi 5, one CPU thread generated **109.55 tokens/s** for a single conversation and **235.61 tokens/s in total** for four simultaneous prompts. Both rates include prompt processing. Four prompts shared the weights and used separate key/value caches.

[Train a model](docs/training.md) · [Build the Pi runtime](native/README.md) · [Reproduce the benchmarks](benchmarks/README.md)

![Pi 5 aggregate generation rates in tokens per second, including prefill. One, two and four threads achieved 109.55, 101.27 and 84.09 for one prompt, and 235.61, 222.97 and 186.22 for four prompts.](docs/pi5-throughput.svg)

The fastest single chat returned its first token in a median **60.43 ms** and used **106.11 MiB** peak resident memory. Four streams on one thread averaged **58.90 tokens/s each**, with **110.55 MiB** peak resident memory. These are short prompts with 32 greedy decisions each. [Measurements and timing details](benchmarks/README.md) include longer-context caveats.

## Try the training pipeline on CPU

The repository contains source, configuration files and measured results. **Weights, tokenizer files and datasets are generated locally.** The following test uses synthetic data and a miniature model. After installation, it runs offline.

```bash
git clone https://github.com/patrickp02/TinyLLM.git
cd TinyLLM
python -m venv .venv
source .venv/bin/activate
python -m pip install "torch>=2.6,<3" --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e ".[dev]"
python -m pytest -q
python -m tinyllm.smoke
```

Use Python 3.11–3.14 with compatible wheels. In PowerShell, activate with `.\.venv\Scripts\Activate.ps1`. For another smoke run, choose a fresh directory with `--output runs/smoke-2`.

The test trains a tokenizer, pretrains a small transformer, resumes from checkpoints, fine-tunes on conversations and runs both FP16 and INT8 exports. Its output only checks the pipeline. The Pi engine requires the full model shape below.

## Build the full model

1. [Prepare the data and train](docs/training.md) with the supplied configuration or local JSONL. The default recipe samples FineWeb-Edu and Cosmopedia for pretraining, then uses Smol-smoltalk for dialogue.
2. [Export the trained checkpoint](docs/training.md#5-export-and-run-locally) with its matching tokenizer. The same FP16 bundle can run through PyTorch and feed the native exporter.
3. [Run on a Pi 5](native/README.md) with a 64-bit OS. The C++ executable includes tokenization, sampling, streaming chat and batching. Inference on the Pi needs no Python, PyTorch or CUDA installation.

## Architecture

| Component | Configuration |
| --- | --- |
| Transformer | 20 decoder blocks, width 640, causal attention |
| Attention | 10 query heads, 2 key/value heads, 64 dimensions per head |
| Feed-forward | SwiGLU, intermediate width 1,792 |
| Positions and normalization | Rotary embeddings and pre-RMSNorm |
| Vocabulary | 16,384 byte-level BPE tokens, tied input and output weights |
| Context | 1,024 tokens shared across the system message, history, prompt and reply |

The [PyTorch model](tinyllm/model.py) trains from random initialization. The [native engine](native/engine.h) packs four rows of 16 signed 8-bit weights into a 64-byte tile. Arm NEON dot-product instructions reuse each tile across up to four inputs. This works for successive prompt positions during prefill and for independent conversations during decoding.

## What the numbers mean

The C++ runtime reached **2.52×** the previous optimized Python runtime's 43.48 tokens/s on the same eight questions, using the original 1,792-wide model. The change includes a different quantization scheme. [The experiment notes](benchmarks/README.md) explain why we kept the wider model and chose an 8-bit output head.

The model can generate short stories and conversational text. It also repeats questions, contradicts itself and gives incorrect factual answers. For example, the benchmarked checkpoint repeated the instruction to count to ten. The speed measurements quantify inference performance. Assess answer quality separately on held-out prompts.

## Repository map

| Path | Purpose |
| --- | --- |
| [configs/](configs/) | Architecture, dataset mixture and training schedules |
| [tinyllm/](tinyllm/) | Data preparation, model, training, export and Python chat |
| [native/](native/) | C++ engine, model converter, package builder and Pi benchmark |
| [benchmarks/](benchmarks/) | Kernel experiments, historical comparisons and [Pi results in CSV](benchmarks/pi5-native.csv) |
| [tests/](tests/) | Attention, tokenization, masking, quantization and resume checks |
