import json
import os
import subprocess
import sys

import torch

from tinyllm.tokenizer import train_tokenizer
from tinyllm.train import load_checkpoint, optimizer_step


def test_grad_scaler_skips_overflow_and_recovers():
    weight = torch.nn.Parameter(torch.tensor(1.0))
    optimizer = torch.optim.SGD([weight], lr=0.1)
    scaler = torch.amp.GradScaler("cpu", init_scale=32)
    scaler.scale(weight * float("inf")).backward()
    optimizer_step(optimizer, scaler, [weight], max_norm=1)
    assert weight.item() == 1.0
    assert scaler.get_scale() == 16
    optimizer.zero_grad(set_to_none=True)
    scaler.scale(weight.square()).backward()
    optimizer_step(optimizer, scaler, [weight], max_norm=1)
    torch.testing.assert_close(weight, torch.tensor(0.9))


def test_resumed_training_matches_uninterrupted(tmp_path):
    def run(module, *args):
        env = dict(os.environ, OMP_NUM_THREADS="2", MKL_NUM_THREADS="2")
        result = subprocess.run([sys.executable, "-m", module, *map(str, args)], env=env,
                                capture_output=True, text=True)
        assert result.returncode == 0, result.stdout + result.stderr
    texts = [f"Document {i}: abc def ghi jkl. " * 5 for i in range(100)]
    file = tmp_path / "source.jsonl"
    file.write_text("\n".join(json.dumps({"text": t}) for t in texts), encoding="utf-8")
    tokenizer_path = tmp_path / "tokenizer.json"
    tok = train_tokenizer(iter(texts), tokenizer_path, 300)
    run("tinyllm.prepare", "data", "--kind", "pretrain", "--file", file,
        "--output", tmp_path / "data", "--tokenizer", tokenizer_path, "--seq-len", 16, "--val-fraction", 0.3)
    model_file = tmp_path / "model.json"
    model_file.write_text(json.dumps(dict(vocab_size=tok.vocab_size, dim=32, n_layers=2, n_heads=4,
                                          n_kv_heads=2, hidden_dim=64, max_seq_len=16)), encoding="utf-8")
    config = dict(model=str(model_file), data=str(tmp_path / "data"), tokenizer=str(tokenizer_path),
                  out_dir=str(tmp_path / "full"), steps=4, batch_size=2, grad_accum=2, seq_len=16, lr=0.001,
                  min_lr_ratio=0.1, warmup_steps=1, weight_decay=0.1, grad_clip=1.0, eval_interval=2,
                  eval_batches=2, save_interval=2, log_interval=1, precision="fp32", seed=42)
    full_config = tmp_path / "full.json"
    full_config.write_text(json.dumps(config), encoding="utf-8")
    run("tinyllm.train", "--config", full_config, "--device", "cpu")
    config["out_dir"] = str(tmp_path / "resumed")
    resumed_config = tmp_path / "resumed.json"
    resumed_config.write_text(json.dumps(config), encoding="utf-8")
    run("tinyllm.train", "--config", resumed_config, "--device", "cpu", "--stop-after", 2)
    run("tinyllm.train", "--config", resumed_config, "--device", "cpu", "--resume", tmp_path / "resumed/latest.pt")
    full = load_checkpoint(tmp_path / "full/latest.pt")
    resumed = load_checkpoint(tmp_path / "resumed/latest.pt")
    assert full["step"] == resumed["step"] == 4
    assert full["tokens_seen"] == resumed["tokens_seen"]
    assert full["rng_states"][0]["sampler"] == resumed["rng_states"][0]["sampler"]
    for name in full["model"]:
        torch.testing.assert_close(full["model"][name], resumed["model"][name], atol=0, rtol=0)
