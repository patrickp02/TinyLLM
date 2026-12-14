"""Compare full greedy generation with the stock and SDOT heads on one INT8 model."""
import argparse
import json
import statistics
import sys
import time

import torch

from real_head_bench import PROMPTS
from tinyllm.inference import chat_prompt, generate, load_bundle
from tinyllm.sdot import SdotHead


@torch.inference_mode()
def verify_and_time_heads(model, heads, encoded, forbidden, args):
    from real_head_bench import timed_sweep

    model.lm_head = heads["unfused"]
    activations = []
    hook = model.lm_head.register_forward_pre_hook(lambda _, inputs: activations.append(inputs[0].clone()))
    try:
        for ids in encoded:
            generate(model, ids, set(), args.tokens, temperature=0, forbidden_ids=forbidden)
    finally:
        hook.remove()
    count = 0
    for index, x in enumerate(activations):
        old = heads["unfused"](x).view(torch.int32).flatten()
        new = heads["fused"](x).view(torch.int32).flatten()
        if not torch.equal(old, new):
            i = int((old != new).nonzero()[0].item())
            raise RuntimeError(f"Logit mismatch at activation {index}, vocab ID {i}: "
                               f"old=0x{old[i].item() & 0xffffffff:08x}, new=0x{new[i].item() & 0xffffffff:08x}")
        count += old.numel()
    timings = {name: [] for name in heads}
    for trial in range(args.repeats):
        for name in list(heads)[::1 if trial % 2 == 0 else -1]:
            heads[name](activations[0])
            timings[name].append(timed_sweep(heads[name], activations))
    return dict(bitwise_identical=True, activations_checked=len(activations), logits_checked=count,
                median_ms_per_head={name: statistics.median(ts) for name, ts in timings.items()},
                head_round_ms_per_projection=timings)


@torch.inference_mode()
def compare_next_tokens(model, encoded, references, forbidden):
    """Replay baseline continuations, forcing each baseline token into the candidate cache."""
    matches = count = 0
    first_matches = 0
    for prompt, reference in zip(encoded, references):
        cache = model.make_cache(1, len(prompt) + len(reference) - 1)
        tokens = torch.tensor([prompt], dtype=torch.long)
        for i, token in enumerate(reference):
            logits, _, _ = model(tokens, cache=cache, use_cache=True, last_only=True)
            scores = logits[0, -1]
            scores[forbidden] = -torch.inf
            same = scores.argmax().item() == token
            if i == 0:
                first_matches += int(same)
            else:
                matches += int(same)
                count += 1
            tokens = torch.tensor([[token]], dtype=torch.long)
    return dict(decode_matches=matches, decode_decisions=count,
                decode_agreement_pct=100 * matches / count if count else None,
                prefill_matches=first_matches, prefill_decisions=len(encoded))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="model")
    parser.add_argument("--tokens", type=int, default=32)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--repeats", type=int, default=4)
    parser.add_argument("--prompt", action="append", help="Repeat to replace the default eight prompts")
    comparison = parser.add_mutually_exclusive_group()
    comparison.add_argument("--unfused-library", help="Compare this original SDOT library against the fused head")
    comparison.add_argument("--gate-up", action="store_true", help="Compare stock and fused SwiGLU with the same SDOT head")
    comparison.add_argument("--full-sdot", action="store_true", help="Compare plain INT8 against both SDOT optimizations together")
    comparison.add_argument("--feed-forward", action="store_true", help="Compare full SDOT against fused INT8 feed-forward decode")
    comparison.add_argument("--qkv", action="store_true", help="Compare separate versus fused QKV on the fastest SDOT setup")
    args = parser.parse_args()
    if min(args.tokens, args.threads, args.repeats) < 1:
        parser.error("tokens, threads and repeats must be positive")
    torch.set_num_threads(args.threads)
    switch_gate_up = args.gate_up or args.full_sdot
    fast_ffn = args.feed_forward or args.qkv
    model, tok = load_bundle(args.model, int8=True, sdot_head=args.gate_up or fast_ffn,
                             sdot_gate_up=switch_gate_up, sdot_down=fast_ffn)
    if switch_gate_up:
        fused_modules = [block.sdot_gate_up for block in model.layers]
    if args.qkv:
        from tinyllm.qkv import install_qkv
        install_qkv(model, retain_originals=True)
        projections = [block.attn.fused_qkv for block in model.layers]
        heads = dict.fromkeys(("separate_qkv", "fused_qkv"), model.lm_head)
    elif args.feed_forward:
        heads = dict.fromkeys(("current_sdot", "fused_ffn"), model.lm_head)
    elif args.full_sdot:
        heads = {"plain_int8": model.lm_head, "full_sdot": SdotHead(model.lm_head).eval()}
    elif args.gate_up:
        heads = dict.fromkeys(("stock_gate_up", "sdot_gate_up"), model.lm_head)
    elif args.unfused_library:
        heads = {"unfused": SdotHead(model.lm_head, library_path=args.unfused_library).eval(),
                 "fused": SdotHead(model.lm_head).eval()}
    else:
        heads = {"int8_stock": model.lm_head, "int8_sdot": SdotHead(model.lm_head).eval()}
    baseline, candidate = heads
    def select(name):
        model.lm_head = heads[name]
        if args.qkv:
            for block, projection in zip(model.layers, projections):
                block.attn.fused_qkv = projection if name == candidate else None
        if args.feed_forward:
            for block in model.layers:
                block.sdot_down = name == candidate
        if switch_gate_up:
            for block, module in zip(model.layers, fused_modules):
                block.sdot_gate_up = module if name == candidate else None
    prompts = args.prompt or PROMPTS
    encoded = []
    for prompt in prompts:
        _, ids = chat_prompt(tok, [
            {"role": "system", "content": "You are a helpful assistant. Give short, clear answers."},
            {"role": "user", "content": prompt}], model.config.max_seq_len - args.tokens)
        encoded.append(ids)
    forbidden = [tok.pad_id, tok.bos_id] + [tok.id(f"<|{role}|>") for role in ("system", "user", "assistant")]
    stops = {tok.end_id, tok.eos_id}
    checks = verify_and_time_heads(model, heads, encoded, forbidden, args) if args.unfused_library else {}
    times = {name: [] for name in heads}
    replies = [{} for _ in prompts]
    reference_tokens = []
    for name in heads:
        select(name)
        generate(model, encoded[0], set(), min(4, args.tokens), temperature=0, forbidden_ids=forbidden)
    for trial in range(args.repeats):
        for name in list(heads)[::1 if trial % 2 == 0 else -1]:
            select(name)
            elapsed = 0.0
            for i, ids in enumerate(encoded):
                start = time.perf_counter()
                output = generate(model, ids, set(), args.tokens, temperature=0, forbidden_ids=forbidden)
                elapsed += time.perf_counter() - start
                if len(output) != args.tokens:
                    raise RuntimeError("Generation returned fewer tokens than requested")
                if trial == 0:
                    end = next((j for j, token in enumerate(output) if token in stops), len(output))
                    replies[i][name] = output[:end]
                    if fast_ffn and name == baseline:
                        reference_tokens.append(output[:end + 1])
            times[name].append(elapsed)
            print(f"Round {trial+1}/{args.repeats} {name}: {elapsed:.2f} s", file=sys.stderr, flush=True)
    total = len(prompts) * args.tokens
    rates = {name: total / statistics.median(seconds) for name, seconds in times.items()}
    comparisons = []
    if fast_ffn:
        select(candidate)
        checks["same_history"] = compare_next_tokens(model, encoded, reference_tokens, forbidden)
    for prompt, pair in zip(prompts, replies):
        comparisons.append(dict(prompt=prompt, same_reply_tokens=pair[baseline] == pair[candidate],
                                **{name: tok.decode(ids) for name, ids in pair.items()}))
    if args.full_sdot:
        matches = sum(item["same_reply_tokens"] for item in comparisons)
        print(f"{args.threads} thread(s) | plain INT8 {rates[baseline]:.2f} tok/s | "
              f"full SDOT {rates[candidate]:.2f} tok/s | {rates[candidate]/rates[baseline]:.3f}x | "
              f"identical replies {matches}/{len(prompts)}", file=sys.stderr)
    print(json.dumps(dict(threads=args.threads, tokens_per_prompt=args.tokens, tokens_per_round=total,
                          tokens_per_second_including_prefill=rates, round_seconds=times,
                          speedup=rates[candidate]/rates[baseline], replies=comparisons, **checks), indent=2))


if __name__ == "__main__":
    main()
