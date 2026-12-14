"""Compare one shared model with independent model processes on a fixed prompt set."""
import argparse
from contextlib import ExitStack, contextmanager
import json
import multiprocessing as mp
import os
from pathlib import Path
import statistics
import threading
import subprocess
import sys
import time


def load_runtime(model_path, plain, shared=False):
    import torch
    from tinyllm.inference import load_bundle
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    model, tok = load_bundle(model_path, int8=True, sdot_head=not plain,
                             sdot_down=not plain, fused_qkv=not plain)
    if shared:
        # Dynamic quantized operators can maintain backend-specific packed state.
        # Lock each operator separately so other layers can execute concurrently.
        from torch.ao.nn.quantized.dynamic import Linear
        from functools import wraps

        def guarded(forward):
            lock = threading.Lock()
            @wraps(forward)
            def call(*args, **kwargs):
                with lock:
                    return forward(*args, **kwargs)
            return call

        for layer in model.modules():
            if isinstance(layer, Linear):
                layer.forward = guarded(layer.forward)
    return model, tok


def worker(pipe, core, model_path, tokens, plain, runtime=None):
    try:
        if core is not None:
            os.sched_setaffinity(0, {core})
        from real_head_bench import PROMPTS
        from tinyllm.inference import generate
        model, tok = runtime if runtime is not None else load_runtime(model_path, plain)
        prompts = [tok.conversation([
            {"role": "system", "content": "You are a helpful assistant. Give short, clear answers."},
            {"role": "user", "content": p}], generation_prompt=True)[0] for p in PROMPTS]
        if max(map(len, prompts)) + tokens > model.config.max_seq_len:
            raise ValueError("The requested tokens exceed the available context")
        banned = [tok.pad_id, tok.bos_id] + [tok.id(f"<|{r}|>") for r in ("system", "user", "assistant")]
        generate(model, prompts[0], set(), min(tokens, 4), temperature=0, forbidden_ids=banned)
        pipe.send(("ready", (list(PROMPTS), os.getpid())))
        while True:
            idx = pipe.recv()
            if idx is None:
                return
            probe = isinstance(idx, tuple)
            if probe:
                idx = idx[0]
            first = None
            def on_token(_):
                nonlocal first
                if first is None:
                    first = time.perf_counter()
                    if probe:
                        pipe.send(("cache_live", None))
                        if pipe.recv() != "resume":
                            raise RuntimeError("Memory probe interrupted")
            start = time.perf_counter()
            ids = generate(model, prompts[idx], set(), tokens, temperature=0,
                           forbidden_ids=banned, on_token=on_token)
            finish = time.perf_counter()
            if len(ids) != tokens:
                raise RuntimeError("Unexpected generation length")
            pipe.send(("result", dict(prompt=idx, core=core, start=start, finish=finish,
                                      first=first, ids=ids)))
    except Exception as exc:
        pipe.send(("error", repr(exc)))
    finally:
        pipe.close()


def receive(pipe, expected):
    try:
        kind, data = pipe.recv()
    except (EOFError, ConnectionError) as exc:
        raise RuntimeError("A worker exited unexpectedly. Check free memory and the kernel OOM log.") from exc
    if kind != expected:
        raise RuntimeError(f"Worker returned {kind}: {data}")
    return data


@contextmanager
def start_worker(args, core, runtime):
    ctx = mp.get_context("spawn")
    pipe, child = ctx.Pipe()
    factory = ctx.Process if runtime is None else threading.Thread
    proc = factory(target=worker, args=(child, core, args.model, args.tokens, args.plain_int8, runtime))
    proc.start()
    if runtime is None:
        child.close()
    try:
        prompts = receive(pipe, "ready")
        yield pipe, prompts
    finally:
        if proc.is_alive():
            try:
                pipe.send(None)
            except (OSError, EOFError):
                pass
        pipe.close()
        proc.join(3)
        if proc.is_alive() and runtime is None:
            proc.terminate()
            proc.join()


def active_pss(pids):
    if not sys.platform.startswith("linux"):
        return None
    total = 0
    for pid in set(pids):
        for line in Path(f"/proc/{pid}/smaps_rollup").read_text().splitlines():
            if line.startswith("Pss:"):
                total += int(line.split()[1])
                break
        else:
            raise RuntimeError("Linux did not report PSS")
    return total / 1024


def measure(args, cores, reference):
    runtime = load_runtime(args.model, args.plain_int8, shared=True) if args.layout == "shared" else None
    with ExitStack() as stack:
        # Sequential startup avoids converting multiple model copies at the same time.
        clients = [stack.enter_context(start_worker(args, c, runtime)) for c in cores]
        pipes = [client[0] for client in clients]
        prompts = clients[0][1][0]
        # Hold one live cache per worker after prefill, outside all timed rounds.
        for i, pipe in enumerate(pipes):
            pipe.send((i,))
        for pipe in pipes:
            receive(pipe, "cache_live")
        try:
            memory = active_pss([os.getpid(), *(client[1][1] for client in clients)])
        finally:
            for pipe in pipes:
                pipe.send("resume")
        for pipe in pipes:
            receive(pipe, "result")
        rounds, durations, first_tokens = [], [], []
        changed = set()
        for trial in range(args.repeats):
            seconds = 0
            for offset in range(0, len(prompts), len(cores)):
                wave = pipes[:len(prompts) - offset]
                for j, pipe in enumerate(wave):
                    pipe.send(offset + j)
                rows = [receive(pipe, "result") for pipe in wave]
                # A common monotonic clock measures overlapping generation across processes.
                seconds += max(r["finish"] for r in rows) - min(r["start"] for r in rows)
                for r in rows:
                    durations.append(r["finish"] - r["start"])
                    first_tokens.append(r["first"] - r["start"])
                    if reference.setdefault(r["prompt"], r["ids"]) != r["ids"]:
                        changed.add(r["prompt"])
            rounds.append(seconds)
            print(f"{len(cores)} worker(s), round {trial+1}: {len(prompts)*args.tokens/seconds:.2f} total tok/s",
                  file=sys.stderr, flush=True)
        latency = statistics.median(durations)
        return dict(layout=args.layout, active_pss_mib=memory, workers=len(cores), cores=cores, round_generation_seconds=rounds,
                    total_tok_s=len(prompts)*args.tokens/statistics.median(rounds),
                    median_request_seconds=latency, median_request_tok_s=args.tokens/latency,
                    median_first_token_ms=1000*statistics.median(first_tokens),
                    differing_prompts=[prompts[i] for i in sorted(changed)])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", default="model")
    p.add_argument("--workers", nargs="+", type=int, default=[1, 2, 4], choices=[1, 2, 4])
    p.add_argument("--tokens", type=int, default=32)
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--output", type=Path, default=Path("results/concurrent.json"))
    p.add_argument("--plain-int8", action="store_true", help="Use portable PyTorch INT8")
    p.add_argument("--unpinned", action="store_true", help="Allow the OS to schedule workers freely")
    p.add_argument("--layouts", nargs="+", choices=["separate", "shared"], default=["separate"])
    p.add_argument("--layout", choices=["separate", "shared"], help=argparse.SUPPRESS)
    args = p.parse_args()
    if min(args.tokens, args.repeats) < 1:
        p.error("tokens and repeats must be positive")
    if not args.unpinned and not hasattr(os, "sched_getaffinity"):
        p.error("CPU pinning requires Linux. Use --unpinned for a portable check.")
    cores = [None]*max(args.workers) if args.unpinned else sorted(os.sched_getaffinity(0))
    if len(cores) < max(args.workers):
        p.error(f"Only {len(cores)} CPUs available")
    for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[key] = "1"
    os.environ["OMP_DYNAMIC"] = "FALSE"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    args.output.parent.mkdir(parents=True, exist_ok=True)
    reference = {}
    if args.layout:
        result = measure(args, cores[:args.workers[0]], reference)
        print(json.dumps([result, reference]))
        return
    results = []
    for n in args.workers:
        for layout in args.layouts:
            # Fresh controller per configuration keeps previous models/allocators out of PSS.
            cmd = [sys.executable, __file__, "--layout", layout, "--workers", str(n), "--model", args.model,
                   "--tokens", str(args.tokens), "--repeats", str(args.repeats), "--output", str(args.output)]
            if args.unpinned:
                cmd.append("--unpinned")
            if args.plain_int8:
                cmd.append("--plain-int8")
            r, ids = json.loads(subprocess.check_output(cmd, text=True))
            differences = [i for i, seq in ids.items() if reference.setdefault(i, seq) != seq]
            r["prompt_indices_differing_from_first_configuration"] = differences
            results.append(r)
            args.output.write_text(json.dumps(dict(model=args.model, plain_int8=args.plain_int8,
                                                   tokens_per_request=args.tokens, results=results), indent=2))
            ram = f"{r['active_pss_mib']:.1f} MiB PSS" if r["active_pss_mib"] is not None else "PSS unavailable"
            print(f"{layout}, {n} worker(s): {r['total_tok_s']:.2f} aggregate tok/s, "
                  f"{r['median_request_tok_s']:.2f} tok/s per request, "
                  f"{r['median_first_token_ms']:.1f} ms to first token, {ram}, "
                  f"{len(set(differences))} prompt(s) differ from first configuration", flush=True)
        pair = {item["layout"]: item for item in results if item["workers"] == n}
        if "shared" in pair and "separate" in pair:
            shared, separate = pair["shared"], pair["separate"]
            print(f"{n} worker(s), shared / separate throughput: "
                  f"{shared['total_tok_s']/separate['total_tok_s']:.3f}x", flush=True)
            if shared["active_pss_mib"] is not None:
                print(f"RAM saved with sharing: "
                      f"{separate['active_pss_mib']-shared['active_pss_mib']:.1f} MiB", flush=True)


if __name__ == "__main__":
    main()
