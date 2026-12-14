"""Stream source datasets into bounded-size, memory-mapped token shards."""
import argparse
from contextlib import ExitStack
import hashlib
from itertools import chain, islice
import json
from pathlib import Path
import random

import numpy as np

from .tokenizer import TextTokenizer, train_tokenizer

DEFAULT_SFT = {"path": "HuggingFaceTB/smol-smoltalk", "split": "train",
               "revision": "f73fe857d519ff6ac5af2ea67c4d3834da7b8bcc"}


def rows_from_source(source, seed=42, shuffle_buffer=10000, columns=None):
    if "file" in source:
        with open(source["file"], encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    yield json.loads(line)
        return
    try:
        from datasets import load_dataset
    except ModuleNotFoundError as error:
        if error.name != "datasets":
            raise
        raise RuntimeError("Install TinyLLM with its data extra to stream Hugging Face datasets.") from error
    ds = load_dataset(source["path"], name=source.get("name"), split=source.get("split", "train"),
                      revision=source.get("revision", "main"), streaming=True)
    if columns is not None:
        ds = ds.select_columns(columns)
    if shuffle_buffer:
        ds = ds.shuffle(seed=seed, buffer_size=shuffle_buffer)
    yield from ds


def mixture(sources, seed=42, columns=None):
    rng = random.Random(seed)
    streams = [iter(rows_from_source(s, seed, columns=columns)) for s in sources]
    weights = [s.get("weight", 1) for s in sources]
    if not weights or any(w <= 0 for w in weights):
        raise ValueError("Sources require positive weights")
    while streams:
        i = rng.choices(range(len(streams)), weights=weights, k=1)[0]
        try:
            yield next(streams[i])
        except StopIteration:
            streams.pop(i)
            weights.pop(i)


def validation_member(content, fraction):
    # Content-based split keeps exact duplicates on the same side.
    digest = hashlib.blake2b(content.encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(digest, "big") / 2**64 < fraction


class ShardWriter:
    def __init__(self, root, split, kind, shard_tokens):
        self.root, self.split, self.kind = root, split, kind
        self.shard_tokens = shard_tokens
        self.shards, self.count = [], 0
        self.tokens = self.masks = None

    def open(self):
        stem = f"{self.split}-{len(self.shards):05d}"
        self.entry = {"tokens": stem + ".bin", "count": 0}
        self.tokens = open(self.root / self.entry["tokens"], "wb", buffering=1 << 20)
        if self.kind == "sft":
            self.entry["mask"] = stem + ".mask.bin"
            self.masks = open(self.root / self.entry["mask"], "wb", buffering=1 << 20)
        self.count = 0

    def write(self, ids, mask=None):
        if self.tokens is None:
            self.open()
        self.tokens.write(np.asarray(ids, dtype="<u2").tobytes())
        if self.masks is not None:
            self.masks.write(np.asarray(mask, dtype="u1").tobytes())
        self.count += len(ids)
        if self.count >= self.shard_tokens:
            self.close_shard()

    def close_shard(self):
        if self.tokens is not None:
            self.tokens.close()
            if self.masks is not None:
                self.masks.close()
            self.entry["count"] = self.count
            self.shards.append(self.entry)
            self.tokens = self.masks = None

    def close(self):
        self.close_shard()


def pretraining_text(row, min_chars, max_chars):
    text = row.get("text") if isinstance(row, dict) else None
    if isinstance(text, str):
        text = text.strip()[:max_chars]
        if text and len(text) >= min_chars:
            return text
    return None


def pretraining_records(rows, tokenizer, args):
    # Bound memory use while letting the Rust tokenizer process documents in parallel.
    while batch := list(islice(rows, 64)):
        texts = [pretraining_text(row, args.min_chars, args.max_chars) for row in batch]
        encoded = iter(tokenizer.encode_batch([text for text in texts if text is not None]))
        for text in texts:
            yield (text, next(encoded) + [tokenizer.eos_id], None) if text is not None else None


def conversation_record(row, tokenizer, args):
    messages = row.get("messages") if isinstance(row, dict) else None
    if not isinstance(messages, list) or not messages:
        return None
    if any(not isinstance(msg, dict) or not isinstance(msg.get("content"), str) for msg in messages):
        return None
    turns = messages[1:] if messages[0].get("role") == "system" else messages
    if not turns or len(turns) % 2 or sum(len(msg["content"]) for msg in messages) > args.max_chars:
        return None
    for i, msg in enumerate(turns):
        role = "assistant" if i % 2 else "user"
        if msg.get("role") != role or not msg["content"].strip():
            return None
    ids, mask = tokenizer.conversation(messages)
    padding = args.seq_len + 1 - len(ids)
    if padding < 0:
        return None
    ids.extend([tokenizer.pad_id] * padding)
    mask.extend([0] * padding)
    # Keep alternate replies to the same initial prompt in the same split.
    return turns[0]["content"].strip(), ids, mask


def prepare(args):
    tokenizer = TextTokenizer(args.tokenizer)
    if tokenizer.vocab_size > 65536:
        raise ValueError("uint16 shards support at most 65536 tokens")
    root = Path(args.output)
    root.mkdir(parents=True, exist_ok=True)
    if any(root.iterdir()):
        raise ValueError(f"Output must be empty: {root}. Use a new directory for each preparation.")
    if not 0 < args.val_fraction < 1:
        raise ValueError("val-fraction must lie between 0 and 1")
    if min(args.seq_len, args.shard_tokens, args.max_chars) < 1 or min(args.max_tokens, args.max_records, args.min_chars) < 0:
        raise ValueError("Sequence length, shard size and max-chars must be positive. Other limits must be nonnegative.")
    sources = json.loads(Path(args.mix).read_text(encoding="utf-8"))["sources"] if args.mix else [{"file": args.file}] if args.file else [DEFAULT_SFT]
    is_sft = args.kind == "sft"
    rows = mixture(sources, args.seed, columns=["messages" if is_sft else "text"])
    records = ((conversation_record(row, tokenizer, args) for row in rows) if is_sft
               else pretraining_records(rows, tokenizer, args))
    stats = {"seen": 0, "kept": 0, "skipped": 0, "train_tokens": 0, "val_tokens": 0}
    if is_sft:
        stats.update(train_target_tokens=0, val_target_tokens=0)
    with ExitStack() as stack:
        writers = {s: ShardWriter(root, s, args.kind, args.shard_tokens) for s in ("train", "val")}
        for w in writers.values():
            stack.callback(w.close)
        for record in records:
            stats["seen"] += 1
            if record is None:
                stats["skipped"] += 1
                continue
            split_key, ids, mask = record
            split = "val" if validation_member(split_key, args.val_fraction) else "train"
            writers[split].write(ids, mask)
            stats["kept"] += 1
            stats[split + "_tokens"] += len(ids)
            if is_sft:
                stats[split + "_target_tokens"] += sum(mask)
            if stats["kept"] % 10000 == 0:
                print(stats, flush=True)
            if args.max_tokens and stats["train_tokens"] + stats["val_tokens"] >= args.max_tokens:
                break
            if args.max_records and stats["kept"] >= args.max_records:
                break
        for w in writers.values():
            w.close()
        meta = {"version": 1, "kind": args.kind, "dtype": "uint16", "seq_len": args.seq_len,
                "tokenizer_sha256": tokenizer.fingerprint, "vocab_size": tokenizer.vocab_size,
                "sources": sources, "seed": args.seed, "val_fraction": args.val_fraction,
                "min_chars": args.min_chars, "max_chars": args.max_chars,
                "split_key": "initial_user_prompt" if is_sft else "prepared_text", "stats": stats,
                "splits": {s: w.shards for s, w in writers.items()}}
        temp_meta = root / "meta.json.tmp"
        temp_meta.write_text(json.dumps(meta, indent=2), encoding="utf-8")
        temp_meta.replace(root / "meta.json")
    print(json.dumps(stats, indent=2))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    tok = sub.add_parser("tokenizer")
    src = tok.add_mutually_exclusive_group(required=True)
    src.add_argument("--mix")
    src.add_argument("--file", help="JSONL rows with a text field")
    tok.add_argument("--output", default="artifacts/tokenizer.json")
    tok.add_argument("--vocab-size", type=int, default=16384)
    tok.add_argument("--max-chars", type=int, default=200_000_000)
    tok.add_argument("--min-chars", type=int, default=100)
    tok.add_argument("--max-doc-chars", type=int, default=100_000)
    tok.add_argument("--val-fraction", type=float, default=0.01)
    tok.add_argument("--seed", type=int, default=42)
    data = sub.add_parser("data")
    data.add_argument("--kind", choices=["pretrain", "sft"], required=True)
    src = data.add_mutually_exclusive_group()
    src.add_argument("--mix")
    src.add_argument("--file", help="JSONL text rows or messages rows")
    data.add_argument("--tokenizer", default="artifacts/tokenizer.json")
    data.add_argument("--output", required=True)
    data.add_argument("--seq-len", type=int, default=1024)
    data.add_argument("--max-tokens", type=int, default=0)
    data.add_argument("--max-records", type=int, default=0)
    data.add_argument("--shard-tokens", type=int, default=16_000_000)
    data.add_argument("--min-chars", type=int, default=100)
    data.add_argument("--max-chars", type=int, default=100_000)
    data.add_argument("--val-fraction", type=float, default=0.01)
    data.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    if args.command == "tokenizer":
        if Path(args.output).exists():
            p.error("Tokenizer already exists. Use a new output path.")
        if args.max_chars < 1 or args.max_doc_chars < 1 or not 0 <= args.min_chars <= args.max_doc_chars:
            p.error("Use a positive character budget and valid document length limits.")
        if not 0 < args.val_fraction < 1:
            p.error("val-fraction must lie between 0 and 1")
        sources = json.loads(Path(args.mix).read_text(encoding="utf-8"))["sources"] if args.mix else [{"file": args.file}]

        def texts():
            count = 0
            for row in mixture(sources, args.seed, columns=["text"]):
                text = pretraining_text(row, args.min_chars, args.max_doc_chars)
                if text is not None and not validation_member(text, args.val_fraction):
                    yield text
                    count += len(text)
                    if count >= args.max_chars:
                        break

        samples = texts()
        first = next(samples, None)
        if first is None:
            p.error("No training documents match the tokenizer filters.")
        tokenizer = train_tokenizer(chain([first], samples), args.output, args.vocab_size)
        print(f"Saved {tokenizer.vocab_size} tokens to {args.output}")
    else:
        if args.kind == "pretrain" and not (args.mix or args.file):
            p.error("Pretraining requires --mix or --file")
        prepare(args)


if __name__ == "__main__":
    main()
