"""Strip optimizer state and optionally quantize for local CPU inference."""
import argparse
import json
from pathlib import Path
import shutil

import torch

from .inference import quantize_cpu
from .model import ModelConfig, Transformer
from .tokenizer import TextTokenizer
from .train import load_checkpoint


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--tokenizer", default="artifacts/tokenizer.json")
    p.add_argument("--output", required=True)
    p.add_argument("--dtype", choices=["fp32", "fp16", "int8"], default="fp16")
    args = p.parse_args()
    root = Path(args.output)
    root.mkdir(parents=True, exist_ok=True)
    if any(root.iterdir()):
        raise ValueError("Export directory must be empty")
    tokenizer = TextTokenizer(args.tokenizer)
    ckpt = load_checkpoint(args.checkpoint, mmap=True)
    if ckpt["tokenizer_sha256"] != tokenizer.fingerprint:
        raise ValueError("Checkpoint and tokenizer do not match")
    model = Transformer.from_weights(ModelConfig(**ckpt["model_config"]), ckpt["model"])
    model.eval()
    if args.dtype == "int8":
        model = quantize_cpu(model, inplace=True)
    elif args.dtype == "fp16":
        model.half()
    torch.save(model.state_dict(), root / "model.pt")
    shutil.copyfile(args.tokenizer, root / "tokenizer.json")
    manifest = {"format_version": 1, "model_config": ckpt["model_config"], "dtype": args.dtype,
                "tokenizer_sha256": tokenizer.fingerprint, "source_step": ckpt["step"],
                "note": "Custom TinyLLM PyTorch bundle; not GGUF or Hugging Face Transformers format"}
    (root / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Exported {args.dtype}: {(root / 'model.pt').stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
