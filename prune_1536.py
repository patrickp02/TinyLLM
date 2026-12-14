"""Build the unretrained 1536-wide TinyLLM from the trained SFT checkpoint."""
import argparse
import json
from pathlib import Path
import shutil

import numpy as np
import torch

from tinyllm.inference import load_bundle
from tinyllm.model import ModelConfig, Transformer
from tinyllm.tokenizer import TextTokenizer
from tinyllm.train import load_checkpoint


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, help="Directory containing runs/sft, data/sft and artifacts")
    args = parser.parse_args()
    torch.set_num_threads(4)
    source = args.source or (Path("tinyllm-finetune") if Path("tinyllm-finetune").is_dir() else Path("."))
    root = Path("artifacts/pruned-1536")
    root.mkdir(parents=True, exist_ok=False)
    checkpoint = load_checkpoint(source / "runs/sft/best.pt", mmap=True)
    cfg = ModelConfig(**checkpoint["model_config"])
    model = Transformer.from_weights(cfg, checkpoint["model"]).eval()
    tokenizer = TextTokenizer(source / "artifacts/tokenizer.json")
    data = source / "data/sft"
    meta = json.loads((data / "meta.json").read_text())
    assert meta["tokenizer_sha256"] == checkpoint["tokenizer_sha256"] == tokenizer.fingerprint
    energies = [torch.zeros(cfg.hidden_dim, dtype=torch.float64) for _ in model.layers]
    def collect(layer):
        def hook(_, inputs):
            energies[layer].add_(inputs[0].square().sum((0, 1)))
        return hook
    hooks = [b.down.register_forward_pre_hook(collect(i)) for i, b in enumerate(model.layers)]
    rng = np.random.default_rng(1536)
    count = 0
    for entry in meta["splits"]["train"]:
        rows = np.memmap(data / entry["tokens"], dtype="<u2", mode="r").reshape(-1, meta["seq_len"] + 1)
        for idx in rng.choice(len(rows), min(4, len(rows)), replace=False):
            ids = rows[idx][:256]
            ids = ids[ids != tokenizer.pad_id].astype(np.int64)
            model(torch.from_numpy(ids).unsqueeze(0), last_only=True)
            count += len(ids)
    for hook in hooks:
        hook.remove()
    weights = dict(checkpoint["model"])
    kept = []
    for i, block in enumerate(model.layers):
        scores = energies[i] * block.down.weight.square().sum(0)
        indices = scores.topk(1536).indices.sort().values
        kept.append(indices.tolist())
        for name, axis in (("gate", 0), ("up", 0), ("down", 1)):
            key = f"layers.{i}.{name}.weight"
            weights[key] = weights[key].index_select(axis, indices)
    cfg.hidden_dim = 1536
    narrow = Transformer.from_weights(cfg, weights)
    weights = narrow.state_dict()
    torch.save(dict(format_version=1, model=weights, model_config=cfg.to_dict(),
                    tokenizer_sha256=tokenizer.fingerprint, step=checkpoint["step"]), root / "init.pt")
    (root / "model_config.json").write_text(json.dumps(cfg.to_dict(), indent=2))
    (root / "pruning.json").write_text(json.dumps(dict(tokens=count, seed=1536, kept=kept)))
    for dtype in ("fp16", "int8"):
        bundle = root / dtype
        bundle.mkdir()
        if dtype == "fp16":
            narrow.half()
            narrow.lm_head.weight = narrow.embed.weight
            state = narrow.state_dict()
        else:
            quantized, _ = load_bundle(root / "fp16", int8=True)
            state = quantized.state_dict()
        torch.save(state, bundle / "model.pt")
        shutil.copyfile(tokenizer.path, bundle / "tokenizer.json")
        manifest = dict(format_version=1, model_config=cfg.to_dict(), dtype=dtype,
                        tokenizer_sha256=tokenizer.fingerprint, source_step=checkpoint["step"])
        (bundle / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print("Calibration tokens:", count, "Parameters:", narrow.num_parameters())


if __name__ == "__main__":
    main()
