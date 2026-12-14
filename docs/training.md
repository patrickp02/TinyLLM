# Training and exporting TinyLLM

Run commands from the repository root. [TinyLLM](../README.md) has two training stages. Pretraining learns to predict the next token in a stream of documents. Supervised fine-tuning (SFT) starts from those weights and learns to respond to a user. Both stages use the same tokenizer.

**Looking for a quick test?** The [CPU smoke run](../README.md#try-the-training-pipeline-on-cpu) exercises both stages using synthetic data. These instructions target the full [98,985,600-parameter model](../configs/model_100m.json).

## Install

Create the environment on a Linux GPU host, then install a CUDA build of PyTorch compatible with the host. [PyTorch's installation selector](https://pytorch.org/get-started/locally/) gives the wheel command. If a rental image already provides PyTorch in an active environment, use that environment.

```bash
nvidia-smi
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
# Install the selected CUDA PyTorch wheel in this environment.
python -m pip install -e ".[data,dev]"
python -c "import torch; print(torch.__version__, torch.cuda.is_available()); print(torch.cuda.get_device_name(0))"
python -m pytest -q
```

The GPU check should print `True` and the GPU name. The `data` extra enables streaming from Hugging Face. For local JSONL, the base dependencies suffice. [requirements-tested.txt](../requirements-tested.txt) records a Windows CPU development environment.

## 1. Train the tokenizer

```bash
python -m tinyllm.prepare tokenizer --mix configs/data_mix.json --output artifacts/tokenizer.json --max-chars 200000000
```

The tokenizer uses byte-level BPE with a target vocabulary of 16,384 entries, including seven control tokens. It excludes texts assigned to validation. Use the same `--min-chars` and `--val-fraction` in both preparation commands. The per-document character limit is `--max-doc-chars` for tokenizer training and `--max-chars` for data preparation.

Keep the exact tokenizer file with every run. Data shards, checkpoints and exports record its SHA-256 fingerprint. A tiny training corpus can produce a smaller vocabulary. In that case adjust `vocab_size` for Python experiments. The C++ runtime needs all 16,384 entries.

## 2. Prepare pretraining data

```bash
python -m tinyllm.prepare data --kind pretrain --mix configs/data_mix.json --output data/pretrain --max-tokens 4100000000
```

[The mixture](../configs/data_mix.json) samples 60% FineWeb-Edu deduplicated and 40% Cosmopedia v2 by **document draws**. Token proportions depend on document lengths. The loader streams the data, shuffles with a bounded buffer, tokenizes in batches and writes memory-mapped uint16 shards. You can prepare these before renting GPU time.

- The cap covers training and validation together. The last document can take the total slightly over the cap. At 4.1 billion tokens, raw token storage is about 8.2 GB. Allow additional space for caches, SFT data and checkpoints.
- Each document ends with an EOS token. A hash of the prepared text assigns exact duplicates to the same split. Near duplicates may still cross the split.
- Training samples contiguous windows with replacement. Windows can span documents within a shard. Shard boundaries exclude some possible windows.
- For your own corpus, replace `--mix configs/data_mix.json` in **both** commands with `--file corpus.jsonl`. Each line must contain a `text` field. The minimum document length defaults to 100 characters.

Tokenizer training requires a new output file. Data preparation and PyTorch export require empty output directories.

## 3. Pretrain

[The one-GPU schedule](../configs/pretrain.json) uses 8 sequences per microbatch, 8 gradient accumulation steps and 1,024 tokens per sequence. That gives 65,536 input positions per optimizer step. The configured 61,036 steps total **4,000,055,296 positions**, including repeated windows. This is a training budget. The retained logs only establish the fine-tuning figures below.

Start with a short run that preserves the full learning rate schedule. Resume the same run with the second command.

```bash
python -m tinyllm.train --config configs/pretrain.json --device cuda --stop-after 100
python -m tinyllm.train --config configs/pretrain.json --device cuda --resume runs/pretrain/latest.pt
```

For a continuous run, omit `--stop-after 100` and run only the first command. AdamW warms up for 1,000 steps to a peak learning rate of 0.0006 and follows cosine decay. The trainer uses BF16 by default. Select `fp16` in the config if native BF16 is unavailable. FP16 uses gradient scaling. CPU training runs in FP32.

### Batch size and cost

Check actual memory use and throughput on the first 100 steps. A 24 GB GPU is a starting point for sizing. If training exceeds memory, reduce `batch_size` and increase `grad_accum` to keep the same product. Try `gradient_checkpointing` to trade compute for activation memory. The optional `compile` setting adds compilation overhead at startup.

Use `remaining_positions / measured_positions_per_second / 3600` for an approximate number of training hours. Add time for validation, saving and data preparation. Multiply by the hourly rate for a cost estimate.

For two GPUs, start a fresh run with the following command. Halve `grad_accum` before launching to keep the global batch unchanged.

```bash
torchrun --standalone --nproc_per_node=2 -m tinyllm.train --config configs/pretrain.json --device cuda
```

### Checkpoints and recovery

| File in the configured output directory | Contents |
| --- | --- |
| `latest.pt` | Model, optimizer, gradient scaler, step, training config, dataset metadata, tokenizer hash and per-rank random states |
| `best.pt` | Resumable checkpoint with the lowest observed validation loss |
| `metrics.jsonl` | Training loss per supervised target, inputs, targets and throughput for each logging window |
| `validation.jsonl` | Validation step and loss |

A full checkpoint is roughly 1.2 GB. Allow room for latest, best and a temporary copy while writing. Copy the checkpoints, tokenizer and configs off any temporary machine.

Use `--resume` with the original schedule, precision, device type, world size and prepared dataset. The trainer checks metadata, so keep the shards unchanged. CUDA kernels can still introduce nondeterminism. For a new schedule or different hardware, choose a fresh `out_dir` and use `--init-from PATH` to load model weights with a new optimizer. Use a fresh directory to branch from an earlier checkpoint.

## 4. Fine-tune for conversation

```bash
python -m tinyllm.prepare data --kind sft --output data/sft
python -m tinyllm.train --config configs/sft.json --device cuda
```

[The SFT config](../configs/sft.json) starts from `runs/pretrain/latest.pt`. Pass `--init-from runs/pretrain/best.pt` to choose the best validation checkpoint instead. The default data source is [Smol-smoltalk](https://huggingface.co/datasets/HuggingFaceTB/smol-smoltalk). For custom data, add `--file conversations.jsonl` to the preparation command. Each line takes this form.

```json
{"messages":[{"role":"system","content":"Give short, clear answers."},{"role":"user","content":"What is a rainbow?"},{"role":"assistant","content":"A rainbow appears when sunlight bends and reflects inside water droplets."}]}
```

An optional system message precedes alternating nonempty user and assistant messages. The last message must come from the assistant. Each conversation is a separate sample. Conversations longer than 1,025 token IDs, including control tokens, are skipped. The initial user message determines the split. Small datasets need enough distinct opening prompts to populate validation.

The [tokenizer](../tinyllm/tokenizer.py) frames each conversation with `<|bos|>`, role markers, `<|end|>` after each message and a final `<|eos|>`. Literal control strings in user text are encoded as content. Generation begins after `<|assistant|>`. Training loss covers assistant content, assistant end markers and final EOS. The loader trims unused padding and the output layer projects only supervised positions.

### Recorded fine-tuning run

The FP16 bundle used for the [Pi experiments](../benchmarks/README.md) was exported at step 3,000. The preparation metadata, training metrics and validation log give the following counts.

| Measurement | Value |
| --- | ---: |
| Conversations read | 460,341 |
| Training / validation conversations retained | 256,568 / 2,502 |
| Conversations skipped by filters | 201,271 |
| Training draws with replacement | 96,000 |
| Nominal input positions | 98,304,000 |
| Supervised target tokens across training | 32,505,143 |
| Validation loss at step 100 / step 3,000 | 1.6433 / 1.3753 |

The run used 8 examples per microbatch and 4 accumulation steps. Validation used 20 sampled microbatches with the same seed at each evaluation. The loss reflects that sample. Review held-out questions, corrections, follow-up turns and factual errors separately.

## 5. Export and run locally

```bash
python -m tinyllm.export --checkpoint runs/sft/best.pt --output artifacts/chat-fp16 --dtype fp16
python -m tinyllm.export --checkpoint runs/sft/best.pt --output artifacts/chat-int8 --dtype int8
python -m tinyllm.chat --model artifacts/chat-int8 --threads 4
python -m tinyllm.benchmark --model artifacts/chat-int8 --threads 4 --tokens 128
```

Keep `model.pt`, `tokenizer.json` and `manifest.json` together. Chat streams tokens, supports `/reset` and `/quit` and drops the oldest complete turns as needed. The default reply budget is 160 tokens. Use `--max-new-tokens 64` for shorter replies or `--temperature 0` for greedy output. Sampling defaults to temperature 0.7, top-k 40 and top-p 0.9. To chat on CUDA, select the float export and pass `--device cuda`.

| Bundle | Approximate weight payload | Runtime |
| --- | ---: | --- |
| FP32 | 396 MB | CPU FP32 or CUDA FP16 |
| FP16 | 198 MB | CPU promotes to FP32, CUDA uses FP16 |
| Dynamic INT8 | 130 MB | PyTorch CPU, floating-point tied embedding and output head |
| [Native Pi export](../native/README.md) | 142 MB | Standalone C++ with INT8 projections and embedded tokenizer |

The figures exclude runtime overhead. PyTorch eager quantization can emit deprecation warnings. Use **the FP16 bundle** as the input to `native.export`. The native and PyTorch INT8 formats have different layouts and quantization rules.

## Dataset provenance

The [pretraining mixture](../configs/data_mix.json) pins both subsets of [SmolLM-Corpus](https://huggingface.co/datasets/HuggingFaceTB/smollm-corpus) to revision `3ba9d605774198c5868892d7a8deda78031a781f`. The [preparation script](../tinyllm/prepare.py) pins Smol-smoltalk to `f73fe857d519ff6ac5af2ea67c4d3834da7b8bcc`. Pin custom remote sources with `revision` too. The default for an unpinned source is `main`.

Review the dataset cards and upstream material, including [FineWeb-Edu](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu) and [SmolTalk](https://huggingface.co/datasets/HuggingFaceTB/smoltalk), for component descriptions and usage terms. The repository distributes preparation code. Training corpora and checkpoints remain local.
