"""Measure local generation speed on an exported bundle."""
import argparse
import json
import time

import torch

from .inference import generate, load_bundle


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", required=True)
    p.add_argument("--device", default="cpu")
    p.add_argument("--int8", action="store_true", help="Apply dynamic INT8 to transformer linears on CPU")
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--tokens", type=int, default=128)
    p.add_argument("--repeats", type=int, default=3)
    args = p.parse_args()
    if args.tokens < 1 or args.repeats < 1:
        p.error("tokens and repeats must be positive")
    torch.set_num_threads(args.threads)
    model, tok = load_bundle(args.model, args.device, int8=args.int8)
    prompt, _ = tok.conversation([{"role": "user", "content": "Explain why the sky is blue."}], generation_prompt=True)
    if len(prompt) + args.tokens > model.config.max_seq_len:
        p.error("prompt plus generated tokens exceeds context")
    def sync():
        if args.device.startswith("cuda"):
            torch.cuda.synchronize()
    generate(model, prompt, set(), max_new_tokens=4, temperature=0)
    sync()
    start = time.perf_counter()
    total = 0
    for _ in range(args.repeats):
        total += len(generate(model, prompt, set(), max_new_tokens=args.tokens, temperature=0))
    sync()
    elapsed = time.perf_counter() - start
    print(json.dumps({"tokens_per_second_including_prefill": total / elapsed, "tokens": total,
                      "seconds": elapsed, "device": args.device, "threads": args.threads,
                      "dynamic_int8_requested": args.int8}, indent=2))


if __name__ == "__main__":
    main()
