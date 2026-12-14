"""Plain INT8 comparison using the Pi 5 prompt set and timing convention."""
import argparse
import statistics
import time

import torch

from real_head_bench import PROMPTS
from tinyllm.inference import generate, load_bundle


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="model", help="TinyLLM INT8 export directory")
    args = parser.parse_args()
    torch.set_num_threads(1)
    model, tok = load_bundle(args.model)
    forbidden = [tok.pad_id, tok.bos_id] + [tok.id(f"<|{r}|>") for r in ("system", "user", "assistant")]
    prompts = [tok.conversation([{"role": "system", "content": "You are a helpful assistant. Give short, clear answers."},
                                 {"role": "user", "content": p}], generation_prompt=True)[0] for p in PROMPTS]
    def run(ids, n):
        return generate(model, ids, set(), n, temperature=0, forbidden_ids=forbidden)
    output = run(prompts[0], 4)
    print("Four-token smoke test passed:", repr(tok.decode(output)), flush=True)
    times = []
    for repeat in range(3):
        start = time.perf_counter()
        for ids in prompts:
            run(ids, 32)
        times.append(time.perf_counter() - start)
        print(f"Round {repeat+1}: {times[-1]:.2f} seconds", flush=True)
    rate = 32 * len(prompts) / statistics.median(times)
    print(f"Pi 3B plain INT8: {rate:.2f} tok/s including prefill (one thread)")
    print(f"Pi 5 plain INT8 / this run: {20.115 / rate:.2f}x")


if __name__ == "__main__":
    main()
