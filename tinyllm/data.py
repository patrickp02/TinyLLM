"""Random contiguous pretraining windows or separate padded SFT examples."""
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np
import torch


@dataclass
class TrainingBatch:
    tokens: torch.Tensor
    targets: torch.Tensor
    n_targets: int
    positions: torch.Tensor | None = None

    def to(self, device):
        positions = None if self.positions is None else self.positions.to(device, non_blocking=True)
        return TrainingBatch(self.tokens.to(device, non_blocking=True),
                             self.targets.to(device, non_blocking=True), self.n_targets, positions)


class TokenDataset:
    def __init__(self, path, split, seq_len, tokenizer_sha256=None):
        root = Path(path)
        self.meta = json.loads((root / "meta.json").read_text(encoding="utf-8"))
        self.kind, self.seq_len = self.meta["kind"], seq_len
        if self.meta["version"] != 1 or self.kind not in {"pretrain", "sft"} or self.meta["dtype"] != "uint16":
            raise ValueError("Unsupported prepared dataset format")
        if tokenizer_sha256 and self.meta["tokenizer_sha256"] != tokenizer_sha256:
            raise ValueError("Data was built with a different tokenizer")
        if self.kind == "sft" and seq_len != self.meta["seq_len"]:
            raise ValueError("SFT sequence length must match prepared data")
        self.shards, self.masks, counts = [], [], []
        for entry in self.meta["splits"][split]:
            size = entry["count"]
            if (root / entry["tokens"]).stat().st_size != size * 2:
                raise ValueError("Token shard size does not match metadata")
            if self.kind == "sft" and (size % (seq_len + 1) or (root / entry["mask"]).stat().st_size != size):
                raise ValueError("Invalid SFT shard size")
            count = size - seq_len if self.kind == "pretrain" else size // (seq_len + 1)
            if count <= 0:
                continue
            self.shards.append(np.memmap(root / entry["tokens"], mode="r", dtype="<u2"))
            if self.kind == "sft":
                self.masks.append(np.memmap(root / entry["mask"], mode="r", dtype="u1"))
            counts.append(count)
        if not counts:
            raise ValueError(f"No usable {split} data: prepare more records (especially validation)")
        self.cumulative = np.cumsum(counts)
        self.shard_starts = self.cumulative - counts
        self.size = int(self.cumulative[-1])

    def _sample_arrays(self, batch_size, rng):
        indices = rng.integers(0, self.size, size=batch_size)
        shards = np.searchsorted(self.cumulative, indices, side="right")
        offsets = indices - self.shard_starts[shards]
        width = self.seq_len + 1
        rows = np.empty((batch_size, width), dtype=np.int64)
        if self.kind == "sft":
            offsets *= width
        for i, (shard, offset) in enumerate(zip(shards, offsets)):
            rows[i] = self.shards[shard][offset:offset + width]
        targets = rows[:, 1:].copy()
        if self.kind == "sft":
            for i, (shard, offset) in enumerate(zip(shards, offsets)):
                targets[i, self.masks[shard][offset + 1:offset + width] == 0] = -100
        return rows[:, :-1], targets

    def batch(self, batch_size, rng, device):
        tokens, targets = self._sample_arrays(batch_size, rng)
        return torch.from_numpy(tokens.copy()).to(device), torch.from_numpy(targets).to(device)

    def training_batch(self, batch_size, rng):
        tokens, targets = self._sample_arrays(batch_size, rng)
        if self.kind == "pretrain":
            return TrainingBatch(torch.from_numpy(tokens.copy()), torch.from_numpy(targets), targets.size)
        rows, columns = np.nonzero(targets != -100)
        if not columns.size:
            raise ValueError("SFT batch has no assistant targets. Check the prepared data.")
        # A causal model can drop right padding after the last supervised position.
        # Power-of-two lengths limit the number of shapes seen by the compiler.
        length = min(self.seq_len, max(32, 1 << int(columns.max()).bit_length()))
        positions = rows * length + columns
        return TrainingBatch(torch.from_numpy(tokens[:, :length].copy()), torch.from_numpy(targets[rows, columns]),
                             columns.size, torch.from_numpy(positions))
