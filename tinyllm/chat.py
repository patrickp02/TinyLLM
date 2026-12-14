"""Interactive local conversation. Use /reset to clear history and /quit to exit."""
import argparse

import torch
from tokenizers.decoders import DecodeStream

from .inference import chat_prompt, generate, load_bundle


def stream_reply(model, tokenizer, prompt, forbidden, args):
    decoder = DecodeStream(skip_special_tokens=True)
    printed = 0

    def emit(token):
        nonlocal printed
        chunk = decoder.step(tokenizer.backend, token)
        if chunk:
            print(chunk, end="", flush=True)
            printed += len(chunk)

    print("Assistant: ", end="", flush=True)
    try:
        ids = generate(model, prompt, {tokenizer.end_id, tokenizer.eos_id}, args.max_new_tokens,
                       args.temperature, args.top_k, args.top_p, forbidden, on_token=emit)
        response = tokenizer.decode(ids)
        # A token limit or stop can leave an incomplete UTF-8 sequence buffered.
        print(response[printed:], end="")
        return response
    finally:
        print(flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", required=True, help="Exported bundle directory")
    p.add_argument("--device", default="cpu")
    p.add_argument("--int8", action="store_true", help="Quantize a float bundle in RAM")
    p.add_argument("--sdot-head", action="store_true", help="Use the Pi 5 W8/A8 SDOT output projection")
    p.add_argument("--sdot-gate-up", action="store_true", help="Use fused SDOT SwiGLU for single-token CPU decode")
    p.add_argument("--sdot-down", action="store_true", help="Fuse gate, up and down into one single-core decode kernel")
    p.add_argument("--fused-qkv", action="store_true", help="Combine INT8 attention projections on CPU")
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--max-new-tokens", type=int, default=160)
    p.add_argument("--temperature", type=float, default=0.7)
    p.add_argument("--top-k", type=int, default=40)
    p.add_argument("--top-p", type=float, default=0.9)
    p.add_argument("--system", default="You are a helpful assistant. Give short, clear answers.")
    p.add_argument("--prompt", help="One-shot prompt, useful for scripted checks")
    args = p.parse_args()
    if args.threads < 1 or (args.prompt is not None and not args.prompt.strip()):
        p.error("Use a positive thread count and, in one-shot mode, a nonempty prompt.")
    torch.set_num_threads(args.threads)
    model, tokenizer = load_bundle(args.model, args.device, args.int8, sdot_head=args.sdot_head,
                                   sdot_gate_up=args.sdot_gate_up, sdot_down=args.sdot_down, fused_qkv=args.fused_qkv)
    if not 0 < args.max_new_tokens < model.config.max_seq_len:
        p.error("max-new-tokens must be positive and smaller than context size")
    system = [{"role": "system", "content": args.system}] if args.system else []
    messages = list(system)
    forbidden = [tokenizer.pad_id, tokenizer.bos_id] + [tokenizer.id(f"<|{r}|>") for r in ("system", "user", "assistant")]
    while True:
        try:
            text = args.prompt if args.prompt is not None else input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if args.prompt is None and text == "/quit":
            break
        if args.prompt is None and text == "/reset":
            messages = list(system)
            continue
        if not text:
            continue
        candidate = messages + [{"role": "user", "content": text}]
        try:
            candidate, prompt = chat_prompt(tokenizer, candidate, model.config.max_seq_len - args.max_new_tokens)
            response = stream_reply(model, tokenizer, prompt, forbidden, args)
        except ValueError as error:
            print(error)
            if args.prompt is not None:
                raise
            continue
        messages = candidate + [{"role": "assistant", "content": response}]
        if args.prompt is not None:
            break


if __name__ == "__main__":
    main()
