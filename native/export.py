"""Convert the trained FP16 bundle to the Pi runtime's little-endian, tiled W8/A8 format."""
import argparse
import json
from pathlib import Path
import struct
import unicodedata

import torch

from tinyllm.inference import load_bundle


def tokenizer_tables(path, output):
    data = json.loads(path.read_text(encoding="utf-8"))
    vocab = data["model"]["vocab"]
    assert data["pre_tokenizer"]["type"] == "ByteLevel" and not data["pre_tokenizer"]["add_prefix_space"]
    assert [vocab[f"<|{name}|>"] for name in ("pad", "bos", "eos", "system", "user", "assistant", "end")] == list(range(7))
    # Reverse the ByteLevel alphabet, including whitespace encoded above U+00FF.
    visible = set(range(33, 127)) | set(range(161, 173)) | set(range(174, 256))
    alphabet = {chr(b): b for b in visible}
    for b in range(256):
        if b not in visible:
            alphabet[chr(256 + len(alphabet) - len(visible))] = b
    for piece, idx in sorted(vocab.items(), key=lambda item: item[1]):
        raw = bytes(alphabet[c] for c in piece) if idx >= 7 else b""
        output.write(struct.pack("<I", len(raw)) + raw)
    merges = data["model"]["merges"]
    output.write(struct.pack("<I", len(merges)))
    for pair in merges:
        a, b = pair.split(" ") if isinstance(pair, str) else pair
        output.write(struct.pack("<III", vocab[a], vocab[b], vocab[a+b]))
    # Compact Unicode category boundaries for the GPT-2 pre-tokenization pattern.
    ranges = []
    for cp in range(0x110000):
        c = chr(cp)
        kind = 0 if c.isspace() and cp not in range(28, 32) else {"L": 1, "N": 2}.get(unicodedata.category(c)[0], 3)
        if not ranges or ranges[-1][1] != kind:
            ranges.append((cp, kind))
    output.write(struct.pack("<I", len(ranges)))
    for start, kind in ranges:
        output.write(struct.pack("<II", start, kind))


def quantize(x):
    scale = x.abs().amax(-1, keepdim=True) / 127
    scale[scale == 0] = 1
    return (x / scale).round().clamp(-127, 127).to(torch.int8), scale


@torch.inference_mode()
def export(bundle, folder):
    torch.set_num_threads(4)
    model, tokenizer = load_bundle(bundle)
    cfg = model.config
    if (cfg.dim, cfg.hidden_dim, cfg.n_layers, cfg.n_heads, cfg.n_kv_heads, cfg.max_seq_len,
            cfg.vocab_size, cfg.norm_eps) != (640, 1792, 20, 10, 2, 1024, 16384, 1e-5):
        raise ValueError("Expected the original 99M TinyLLM architecture")
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / "tinyllm.bin").open("wb") as out:
        def write(x):
            assert out.tell() % 64 == 0
            out.write(x.contiguous().numpy().tobytes())

        def matrix(*layers):
            # PyTorch reference uses exact integer-valued inputs and weights in FP32.
            weights, scales = quantize(torch.cat([layer.weight for layer in layers]))
            rows, cols = weights.shape
            write(weights.reshape(rows // 4, 4, cols // 16, 16).transpose(1, 2))
            write(scales)
            for layer, w, s in zip(layers, weights.split([l.out_features for l in layers]),
                                   scales.split([l.out_features for l in layers])):
                def project(x, w=w.float(), s=s.T):
                    q, scale = quantize(x)
                    return (torch.nn.functional.linear(q.float(), w) * scale) * s
                layer.forward = project

        out.write(b"TINYPI01".ljust(64, b"\0"))
        write(model.embed.weight)
        write(model.rope_cos)
        write(model.rope_sin)
        for block in model.layers:
            write(block.attn_norm.weight)
            matrix(block.attn.q_proj, block.attn.k_proj, block.attn.v_proj)
            matrix(block.attn.o_proj)
            write(block.ffn_norm.weight)
            matrix(block.gate, block.up)
            matrix(block.down)
        write(model.norm.weight)
        matrix(model.lm_head)
        tokenizer_tables(bundle / "tokenizer.json", out)
    prompt, _ = tokenizer.conversation([{"role": "user", "content": "Hello!"}], generation_prompt=True)
    logits, _, _ = model(torch.tensor([prompt]))
    with (folder / "reference.bin").open("wb") as out:
        out.write(struct.pack("<I", len(prompt)))
        out.write(struct.pack(f"<{len(prompt)}I", *prompt))
        out.write(logits.contiguous().numpy().tobytes())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    default_bundle = Path("artifacts/chat-fp16")
    previous_bundle = Path("tinyllm-finetune/artifacts/chat-fp16")
    if not default_bundle.exists() and previous_bundle.is_dir():
        default_bundle = previous_bundle
    parser.add_argument("--model", type=Path, default=default_bundle, help="TinyLLM floating-point bundle")
    parser.add_argument("--output", type=Path, default=Path("artifacts/pi-native"))
    args = parser.parse_args()
    export(args.model, args.output)
