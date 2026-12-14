"""One-thread 1792 vs 1536 comparison. Each timed sweep gets a fresh worker."""
import argparse
import json
import statistics
import subprocess
import sys
import time
from pathlib import Path


def sweep(args):
    import torch
    from real_head_bench import PROMPTS
    from tinyllm.inference import load_bundle, generate

    torch.set_num_threads(1)
    pi5 = args.board == "pi5"
    model, tok = load_bundle(args.worker, int8=True, sdot_head=pi5, sdot_down=pi5, fused_qkv=pi5)
    prompts = [tok.conversation([
        {"role": "system", "content": "You are a helpful assistant. Give short, clear answers."},
        {"role": "user", "content": prompt}], generation_prompt=True)[0] for prompt in PROMPTS]
    banned = [tok.pad_id, tok.bos_id] + [tok.id(f"<|{r}|>") for r in ("system", "user", "assistant")]
    def run(ids, length):
        return generate(model, ids, set(), length, temperature=0, forbidden_ids=banned)
    run(prompts[0], 4)
    seconds = 0
    replies = {}
    for prompt, ids in zip(PROMPTS, prompts):
        start = time.perf_counter()
        result = run(ids, args.tokens)
        seconds += time.perf_counter() - start
        assert len(result) == args.tokens
        stop = next((i for i, token in enumerate(result) if token in (tok.end_id, tok.eos_id)), len(result))
        replies[prompt] = tok.decode(result[:stop])
    data = dict(width=model.config.hidden_dim, seconds=seconds, tokens=args.tokens * len(prompts), replies=replies)
    if sys.platform.startswith("linux"):
        import resource
        data["peak_process_mib"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    print(json.dumps(data))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("board", choices=("pi5", "pi3"))
    p.add_argument("--tokens", type=int, default=32)
    p.add_argument("--repeats", type=int, default=4)
    p.add_argument("--original", default="../model", help="Original TinyLLM bundle")
    p.add_argument("--pruned", default="model-1536", help="Pruned TinyLLM bundle of the same precision")
    p.add_argument("--worker", help=argparse.SUPPRESS)
    args = p.parse_args()
    if min(args.tokens, args.repeats) < 1:
        p.error("tokens and repeats must be positive")
    if args.worker:
        sweep(args)
        return
    paths = {"1792": args.original, "1536": args.pruned}
    meta = [json.loads((Path(path) / "manifest.json").read_text()) for path in paths.values()]
    if meta[0]["tokenizer_sha256"] != meta[1]["tokenizer_sha256"] or meta[0]["dtype"] != meta[1]["dtype"]:
        p.error("Expected matching tokenizer and on-disk precision for both models")
    values = {key: [] for key in paths}
    for trial in range(args.repeats):
        for width in list(paths)[::1 if trial % 2 == 0 else -1]:
            entry = ["-m", __spec__.name] if __spec__ else [__file__]
            row = json.loads(subprocess.check_output([sys.executable, *entry, args.board, "--worker",
                               paths[width], "--tokens", str(args.tokens)], text=True))
            assert row["width"] == int(width)
            values[width].append(row)
            print(f"Round {trial+1}: width {width}, {row['tokens']/row['seconds']:.2f} tok/s",
                  flush=True, file=sys.stderr)
    stats = {}
    for width, rows in values.items():
        times = [r["seconds"] for r in rows]
        stats[width] = dict(tokens_per_second=rows[0]["tokens"]/statistics.median(times),
                            round_seconds=times, replies=rows[0]["replies"],
                            peak_process_mib=max(r.get("peak_process_mib", 0) for r in rows))
    print(json.dumps(dict(board=args.board, threads=1, results=stats,
                          speedup=stats["1536"]["tokens_per_second"]/stats["1792"]["tokens_per_second"]), indent=2))


if __name__ == "__main__":
    main()
