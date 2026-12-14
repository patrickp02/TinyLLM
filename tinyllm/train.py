"""Single-GPU or torchrun DDP training with AMP and resumable checkpoints."""
import argparse
from contextlib import nullcontext
from inspect import signature
import json
import math
import os
from pathlib import Path
import shutil
import tempfile
import time

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

from .data import TokenDataset
from .model import ModelConfig, Transformer
from .tokenizer import TextTokenizer


def learning_rate(step, cfg):
    warmup = cfg["warmup_steps"]
    if step < warmup:
        return cfg["lr"] * (step + 1) / max(1, warmup)
    progress = min(1.0, (step - warmup) / max(1, cfg["steps"] - warmup - 1))
    return cfg["lr"] * (cfg["min_lr_ratio"] + (1 - cfg["min_lr_ratio"]) * 0.5 * (1 + math.cos(math.pi * progress)))


def load_checkpoint(path, *, mmap=False):
    # Only tensors and simple Python containers are serialized; no arbitrary pickle globals.
    payload = torch.load(path, map_location="cpu", weights_only=True, mmap=mmap)
    if payload.get("format_version") != 1:
        raise ValueError("Unsupported TinyLLM checkpoint format")
    return payload


def atomic_save(payload, path):
    with tempfile.TemporaryDirectory(dir=path.parent) as temp_dir:
        temp = Path(temp_dir) / path.name
        torch.save(payload, temp)
        temp.replace(path)


def update_best(latest, best):
    # A hard link keeps a full resumable best checkpoint without serializing it twice.
    with tempfile.TemporaryDirectory(dir=best.parent) as temp_dir:
        snapshot = Path(temp_dir) / best.name
        try:
            os.link(latest, snapshot)
        except OSError:
            shutil.copyfile(latest, snapshot)
        snapshot.replace(best)


def optimizer_step(optimizer, scaler, parameters, max_norm):
    scaler.unscale_(optimizer)
    # FP16 overflows are recorded by unscale_. GradScaler then skips the update and
    # reduces the scale. Without GradScaler we must stop before corrupting weights.
    torch.nn.utils.clip_grad_norm_(parameters, max_norm, error_if_nonfinite=not scaler.is_enabled())
    scaler.step(optimizer)
    scaler.update()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--resume", help="Restore optimizer, scheduler position and per-rank RNG")
    parser.add_argument("--init-from", help="Load model only for a fresh training stage")
    parser.add_argument("--steps", type=int)
    parser.add_argument("--stop-after", type=int, help="Save and exit after this many additional steps, preserving the LR schedule")
    parser.add_argument("--device", choices=["cpu", "cuda"])
    args = parser.parse_args()
    cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
    if args.steps is not None:
        cfg["steps"] = args.steps
    if args.resume and args.init_from:
        parser.error("--resume and --init-from are mutually exclusive")
    if args.stop_after is not None and args.stop_after <= 0:
        parser.error("--stop-after must be positive")
    for key in ("steps", "batch_size", "grad_accum", "seq_len", "eval_interval", "eval_batches", "save_interval", "log_interval"):
        if cfg[key] <= 0:
            raise ValueError(f"{key} must be positive")
    if cfg["warmup_steps"] < 0 or not 0 <= cfg["min_lr_ratio"] <= 1:
        raise ValueError("Use nonnegative warmup_steps and a min_lr_ratio in [0, 1]")
    if not math.isfinite(cfg["lr"]) or cfg["lr"] <= 0 or not math.isfinite(cfg["grad_clip"]) or cfg["grad_clip"] <= 0:
        raise ValueError("lr and grad_clip must be positive and finite")
    rank, local_rank, world = int(os.environ.get("RANK", 0)), int(os.environ.get("LOCAL_RANK", 0)), int(os.environ.get("WORLD_SIZE", 1))
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    if device.type == "cuda":
        if not torch.cuda.is_available():
            parser.error("CUDA is unavailable. Check the NVIDIA driver and the installed PyTorch build.")
        device = torch.device("cuda", local_rank)
        torch.cuda.set_device(device)
        torch.set_float32_matmul_precision("high")
    if world > 1:
        dist.init_process_group("nccl" if device.type == "cuda" else "gloo")
    try:
        run_training(args, cfg, device, rank, world)
    finally:
        if world > 1:
            dist.destroy_process_group()


def run_training(args, cfg, device, rank, world):
    output = Path(cfg["out_dir"])
    latest, best = output / "latest.pt", output / "best.pt"
    resume_path = Path(args.resume).resolve() if args.resume else None
    if latest.exists() and resume_path != latest.resolve():
        raise ValueError("To continue this output directory, resume from its latest.pt. Use a fresh out_dir for a separate run.")
    if not latest.exists() and best.exists() and resume_path != best.resolve():
        raise ValueError("Output already contains best.pt. Choose a fresh out_dir to resume or start another run.")
    precision = cfg.get("precision", "bf16")
    if precision not in ("fp32", "bf16", "fp16"):
        raise ValueError("precision must be fp32, bf16, or fp16")
    if device.type == "cpu":
        precision = "fp32"
    if precision == "bf16" and not torch.cuda.is_bf16_supported(including_emulation=False):
        raise ValueError("GPU lacks native BF16 support. Set precision to fp16.")

    def amp():
        if precision == "fp32":
            return nullcontext()
        return torch.autocast("cuda", dtype=torch.bfloat16 if precision == "bf16" else torch.float16)

    seed = cfg["seed"] + rank
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    tokenizer = TextTokenizer(cfg["tokenizer"])
    model_cfg = ModelConfig.load(cfg["model"])
    if model_cfg.vocab_size != tokenizer.vocab_size:
        raise ValueError(f"Model vocabulary {model_cfg.vocab_size} != tokenizer {tokenizer.vocab_size}; update model JSON")
    if cfg["seq_len"] > model_cfg.max_seq_len:
        raise ValueError("Training sequence length exceeds model context")
    train = TokenDataset(cfg["data"], "train", cfg["seq_len"], tokenizer.fingerprint)
    val = TokenDataset(cfg["data"], "val", cfg["seq_len"], tokenizer.fingerprint)
    ckpt = None
    initial = args.resume or args.init_from or cfg.get("init_from")
    if initial:
        ckpt = load_checkpoint(initial, mmap=not args.resume)
        if ckpt["model_config"] != model_cfg.to_dict() or ckpt["tokenizer_sha256"] != tokenizer.fingerprint:
            raise ValueError("Checkpoint model/tokenizer does not match current configuration")
        weights = ckpt["model"]
        if not args.resume and device.type == "cpu":
            # Copy only the trained weights so the mapped source file can be released.
            weights = {name: tensor.clone() for name, tensor in weights.items() if name != "lm_head.weight"}
            weights["lm_head.weight"] = weights["embed.weight"]
        model = Transformer.from_weights(model_cfg, weights)
        del weights
    else:
        model = Transformer(model_cfg)
    model.to(device)
    model.gradient_checkpointing = cfg.get("gradient_checkpointing", False)
    decay, no_decay = [], []
    for p in model.parameters():
        (decay if p.ndim >= 2 else no_decay).append(p)
    optimizer = torch.optim.AdamW([{"params": decay, "weight_decay": cfg["weight_decay"]},
                                  {"params": no_decay, "weight_decay": 0.0}],
                                 lr=cfg["lr"], betas=(0.9, 0.95), eps=1e-8, fused=device.type == "cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=precision == "fp16")
    start_step, best_val, tokens_seen = 0, float("inf"), 0
    if args.resume:
        # Changing LR, batch or schedule mid-resume silently changes the experiment.
        old_cfg = ckpt["train_config"]
        for key in cfg:
            if key not in ("out_dir", "data", "tokenizer", "model", "compile", "log_interval", "eval_interval", "save_interval", "gradient_checkpointing") and cfg[key] != old_cfg.get(key):
                raise ValueError(f"Resume configuration differs at {key}; use the original config or --init-from")
        if ckpt["world_size"] != world:
            raise ValueError("Exact resume requires the same world size; use --init-from to change it")
        if ckpt["data_meta"] != train.meta:
            raise ValueError("Resume requires the original prepared dataset")
        state = ckpt["rng_states"][rank]
        if (state["cuda"] is not None) != (device.type == "cuda") or ckpt.get("precision", precision) != precision:
            raise ValueError("Resume requires the same device type and precision. Use --init-from to change either.")
        optimizer.load_state_dict(ckpt["optimizer"])
        scaler.load_state_dict(ckpt["scaler"])
        start_step, best_val, tokens_seen = ckpt["step"], ckpt["best_val"], ckpt["tokens_seen"]
        rng.bit_generator.state = state["sampler"]
        torch.set_rng_state(state["torch"])
        if device.type == "cuda":
            torch.cuda.set_rng_state(state["cuda"], device)
    del ckpt
    raw_model = model
    if cfg.get("compile", False):
        model = torch.compile(model, dynamic=train.kind == "sft")
    if world > 1:
        # The RoPE buffers never change during training.
        buffer_option = "forward_sync_buffers" if "forward_sync_buffers" in signature(DDP).parameters else "broadcast_buffers"
        model = DDP(model, device_ids=[device.index] if device.type == "cuda" else None,
                    gradient_as_bucket_view=True, **{buffer_option: False})
    output.mkdir(parents=True, exist_ok=True)
    nominal_step_tokens = cfg["batch_size"] * cfg["grad_accum"] * cfg["seq_len"] * world
    if rank == 0:
        (output / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
        print(f"Parameters: {raw_model.num_parameters():,}; {device}; {precision}; world={world}", flush=True)
        print(f"Nominal input positions per step: {nominal_step_tokens:,}", flush=True)
    if start_step >= cfg["steps"]:
        return

    @torch.inference_mode()
    def evaluate():
        # Use the unwrapped model so every rank can evaluate an equal fixed workload.
        raw_model.eval()
        val_rng = np.random.default_rng(cfg["seed"] + 100_000 + rank)
        sums = torch.zeros(2, device=device, dtype=torch.float64)
        supervised = 0
        with amp():
            for _ in range(cfg["eval_batches"]):
                batch = val.training_batch(cfg["batch_size"], val_rng).to(device)
                _, loss, _ = raw_model(batch.tokens, batch.targets, loss_only=True, target_positions=batch.positions)
                sums[0] += loss.double()
                supervised += batch.n_targets
        sums[1] = supervised
        if world > 1:
            dist.all_reduce(sums)
        raw_model.train()
        return (sums[0] / sums[1]).item()

    def save(step, improved=False):
        state = {"sampler": rng.bit_generator.state, "torch": torch.get_rng_state(),
                 "cuda": torch.cuda.get_rng_state(device) if device.type == "cuda" else None}
        states = [None] * world
        if world > 1:
            dist.all_gather_object(states, state)
        else:
            states[0] = state
        if rank == 0:
            payload = {"format_version": 1, "model": raw_model.state_dict(), "model_config": model_cfg.to_dict(),
                       "optimizer": optimizer.state_dict(), "scaler": scaler.state_dict(),
                       "step": step, "best_val": best_val, "tokens_seen": tokens_seen,
                       "tokenizer_sha256": tokenizer.fingerprint, "train_config": cfg,
                       "data_meta": train.meta, "world_size": world, "rng_states": states, "precision": precision}
            atomic_save(payload, latest)
            if improved:
                update_best(latest, best)
        if world > 1:
            dist.barrier()

    model.train()
    optimizer.zero_grad(set_to_none=True)
    window_start = time.perf_counter()
    window_loss = torch.zeros((), device=device)
    window_targets, window_inputs = 0, 0
    end_step = min(cfg["steps"], start_step + args.stop_after) if args.stop_after else cfg["steps"]
    for step in range(start_step, end_step):
        lr = learning_rate(step, cfg)
        for group in optimizer.param_groups:
            group["lr"] = lr
        batches = [train.training_batch(cfg["batch_size"], rng) for _ in range(cfg["grad_accum"])]
        local_targets = sum(batch.n_targets for batch in batches)
        normalization = 1.0 / local_targets
        if world > 1 and train.kind == "sft":
            # DDP averages gradients. Normalize by the total labels across ranks.
            supervised = torch.tensor(local_targets, device=device, dtype=torch.float32)
            dist.all_reduce(supervised)
            normalization = world / supervised
        for micro, host_batch in enumerate(batches):
            batch = host_batch.to(device)
            sync = model.no_sync() if world > 1 and micro < cfg["grad_accum"] - 1 else nullcontext()
            with sync:
                with amp():
                    _, loss, _ = model(batch.tokens, batch.targets, loss_only=True, target_positions=batch.positions)
                scaler.scale(loss * normalization).backward()
            window_loss.add_(loss.detach())
        optimizer_step(optimizer, scaler, raw_model.parameters(), cfg["grad_clip"])
        optimizer.zero_grad(set_to_none=True)
        tokens_seen += nominal_step_tokens
        window_inputs += sum(batch.tokens.numel() for batch in batches)
        window_targets += local_targets
        done = step + 1
        if done % cfg["log_interval"] == 0 or done == end_step:
            counts = torch.tensor([window_targets, window_inputs], device=device, dtype=torch.float64)
            totals = torch.cat((window_loss.double().view(1), counts))
            if world > 1:
                dist.all_reduce(totals)
            if rank == 0:
                summed_loss, target_count, input_count = totals.tolist()
                elapsed = time.perf_counter() - window_start
                loss_value = summed_loss / target_count
                record = {"step": done, "loss": loss_value if math.isfinite(loss_value) else None,
                          "lr": lr, "tokens_seen": tokens_seen, "input_tokens": int(input_count),
                          "target_tokens": int(target_count), "tokens_per_second": input_count / elapsed}
                if scaler.is_enabled():
                    record["grad_scale"] = scaler.get_scale()
                print(json.dumps(record), flush=True)
                with open(output / "metrics.jsonl", "a", encoding="utf-8") as f:
                    f.write(json.dumps(record) + "\n")
            window_loss.zero_()
            window_inputs, window_targets, window_start = 0, 0, time.perf_counter()
        maintenance_start = time.perf_counter()
        improved = False
        if done % cfg["eval_interval"] == 0 or done == end_step:
            value = evaluate()
            if not math.isfinite(value):
                raise FloatingPointError("Validation loss is non-finite")
            improved = value < best_val
            best_val = min(best_val, value)
            if rank == 0:
                print(f"validation step={done} loss={value:.4f} perplexity={math.exp(min(value, 20)):.2f}", flush=True)
                with open(output / "validation.jsonl", "a", encoding="utf-8") as f:
                    f.write(json.dumps({"step": done, "loss": value}) + "\n")
        if improved or done % cfg["save_interval"] == 0 or done == end_step:
            save(done, improved)
        window_start += time.perf_counter() - maintenance_start


if __name__ == "__main__":
    main()
