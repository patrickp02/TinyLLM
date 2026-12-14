"""Run an offline miniature pretrain -> SFT -> INT8 export -> chat workflow."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

from .tokenizer import train_tokenizer


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", default="runs/smoke")
    args = p.parse_args()
    root = Path(args.output).resolve()
    root.mkdir(parents=True, exist_ok=True)
    if any(root.iterdir()):
        p.error("Use an empty output directory")
    texts = [f"Example {i}. The sky is blue. A friendly assistant gives short clear answers. We learn by reading and asking questions. " * 3 for i in range(300)]
    records = [{"messages": [{"role": "user", "content": f"Say hello to person {i}."},
                             {"role": "assistant", "content": f"Hello, person {i}!"}]} for i in range(300)]
    text_file, chat_file = root / "text.jsonl", root / "chat.jsonl"
    text_file.write_text("\n".join(json.dumps({"text": t}) for t in texts), encoding="utf-8")
    chat_file.write_text("\n".join(json.dumps(r) for r in records), encoding="utf-8")
    tokenizer_file = root / "tokenizer.json"
    tokenizer = train_tokenizer(iter(texts), tokenizer_file, vocab_size=512)
    model_file = root / "model.json"
    model_file.write_text(json.dumps(dict(vocab_size=tokenizer.vocab_size, dim=64, n_layers=2, n_heads=4,
                                          n_kv_heads=2, hidden_dim=160, max_seq_len=64)), encoding="utf-8")
    def run(module, *arguments):
        subprocess.run([sys.executable, "-m", module, *map(str, arguments)], check=True,
                       env=dict(os.environ, OMP_NUM_THREADS="2", MKL_NUM_THREADS="2"))
    for kind, file in (("pretrain", text_file), ("sft", chat_file)):
        run("tinyllm.prepare", "data", "--kind", kind, "--file", file, "--output", root / f"data-{kind}",
            "--tokenizer", tokenizer_file, "--seq-len", 64, "--val-fraction", 0.15, "--shard-tokens", 10000)
        config = dict(model=str(model_file), data=str(root / f"data-{kind}"), tokenizer=str(tokenizer_file),
                      out_dir=str(root / kind), steps=4, batch_size=2, grad_accum=2, seq_len=64,
                      lr=0.001, min_lr_ratio=0.1, warmup_steps=1, weight_decay=0.01, grad_clip=1.0,
                      eval_interval=2, eval_batches=2, save_interval=2, log_interval=1, precision="fp32", seed=42)
        if kind == "sft":
            config["init_from"] = str(root / "pretrain/latest.pt")
        config_file = root / f"{kind}.json"
        config_file.write_text(json.dumps(config), encoding="utf-8")
        run("tinyllm.train", "--config", config_file, "--device", "cpu", "--stop-after", 2)
        run("tinyllm.train", "--config", config_file, "--device", "cpu", "--resume", root / kind / "latest.pt")
    for dtype in ("fp16", "int8"):
        run("tinyllm.export", "--checkpoint", root / "sft/latest.pt", "--tokenizer", tokenizer_file,
            "--output", root / f"export-{dtype}", "--dtype", dtype)
        run("tinyllm.chat", "--model", root / f"export-{dtype}", "--prompt", "Hello", "--max-new-tokens", 8,
            "--system", "", "--temperature", 0)
    print("Smoke workflow passed. These tiny synthetic runs do not produce a useful chatbot.")


if __name__ == "__main__":
    main()
