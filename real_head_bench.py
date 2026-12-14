"""Compare the real TinyLLM vocabulary head in FP32, W4/A8 SDOT and W8/A8 SDOT on a Pi 5.

Copy this file into the extracted tinyllm-pi directory and run with .venv/bin/python.
"""
import argparse
import ctypes
import json
from pathlib import Path
import platform
import statistics
import subprocess
import tempfile
import time

import numpy as np
import torch
from tinyllm.inference import generate, load_bundle

PROMPTS = (
    "How are you today?",
    "What color is a ripe banana?",
    "Give me three ways to keep a houseplant healthy.",
    "Explain why the sky is blue in simple words.",
    "Write a short story about a dog named Milo.",
    "How do I make scrambled eggs?",
    "What is the difference between a river and a lake?",
    "Count from one to ten.",
)

# Link to the exact packed_sdot function already shipped with the Pi kit.
WRAPPER = r"""
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <arm_neon.h>
void packed_sdot(const uint8_t*, const int8_t*, int32_t*);
void byte_sdot(const int8_t* weights, const int8_t* x, int32_t* out) {
    for (int r = 0; r < 16384; r += 4) {
        int32x4_t sums[4] = {};
        for (int c = 0; c < 640; c += 16) {
            const auto activation = vld1q_s8(x + c);
            for (int i = 0; i < 4; ++i) {
                const auto w = vld1q_s8(weights + (r + i) * 640 + c);
                sums[i] = vdotq_s32(sums[i], w, activation);
            }
        }
        for (int i = 0; i < 4; ++i) out[r + i] = vaddvq_s32(sums[i]);
    }
}
template<auto kernel, typename Weight>
void project(const Weight* weights, const float* scales,
                        const float* x, float* out) {
    alignas(64) int8_t q[640];
    alignas(64) int32_t accum[16384];
    float peak = 0;
    for (int c = 0; c < 640; ++c) peak = std::max(peak, std::abs(x[c]));
    const float scale = peak ? peak / 127.f : 1.f;
    for (int c = 0; c < 640; ++c)
        q[c] = static_cast<int8_t>(std::clamp(std::nearbyint(x[c] / scale), -127.f, 127.f));
    kernel(weights, q, accum);
    for (int r = 0; r < 16384; ++r) out[r] = accum[r] * scale * scales[r];
}
extern "C" void project4(const uint8_t* w, const float* scales, const float* x, float* out) {
    project<packed_sdot>(w, scales, x, out);
}
extern "C" void project8(const int8_t* w, const float* scales, const float* x, float* out) {
    project<byte_sdot>(w, scales, x, out);
}
"""


def pack_weights(weight, bits):
    limit = (1 << (bits - 1)) - 1
    scales = np.max(np.abs(weight), axis=1) / np.float32(limit)
    scales[scales == 0] = 1
    signed = np.rint(weight / scales[:, None]).clip(-limit, limit).astype(np.int8)
    if bits == 8:
        return signed, scales, signed
    tiles = (signed + 8).astype(np.uint8).reshape(4096, 4, 80, 8).transpose(0, 2, 1, 3)
    packed = np.ascontiguousarray(tiles[..., :4] | (tiles[..., 4:] << 4))
    return packed, scales, signed


def timed_sweep(fn, xs):
    start = time.perf_counter_ns()
    for x in xs:
        fn(x)
    return (time.perf_counter_ns() - start) / (1e6 * len(xs))


@torch.inference_mode()
def make_projection(head, bits, project, first):
    weights, scales, signed = pack_weights(head.weight.numpy(), bits)
    out = np.empty(16384, dtype=np.float32)
    def native(x):
        project(weights.ctypes.data, scales.ctypes.data, x.data_ptr(), out.ctypes.data)
        return out

    vector = first.numpy().reshape(-1)
    scale = np.max(np.abs(vector)) / np.float32(127) or np.float32(1)
    qx = np.rint(vector / scale).clip(-127, 127).astype(np.int32)
    expected = (signed @ qx).astype(np.float32) * scale * scales
    np.testing.assert_allclose(native(first), expected, rtol=2e-6, atol=1e-5)
    return native


@torch.inference_mode()
def run(args, project4, project8):
    torch.set_num_threads(args.threads)
    model, tok = load_bundle(args.model, "cpu", int8=True)
    head = model.lm_head
    if tuple(head.weight.shape) != (16384, 640) or head.weight.dtype != torch.float32:
        raise ValueError("Expected the TinyLLM 16384 x 640 FP32 head")
    xs = []
    hook = head.register_forward_pre_hook(lambda mod, inputs: xs.append(inputs[0].clone()))
    forbidden = [tok.pad_id, tok.bos_id] + [tok.id(f"<|{r}|>") for r in ("system", "user", "assistant")]
    try:
        for prompt in args.prompt or PROMPTS:
            ids, _ = tok.conversation([
                {"role": "system", "content": "You are a helpful assistant. Give short, clear answers."},
                {"role": "user", "content": prompt}], generation_prompt=True)
            generate(model, ids, {tok.end_id, tok.eos_id}, args.tokens, temperature=0, forbidden_ids=forbidden)
    finally:
        hook.remove()
    del model
    native_heads = {"sdot_4bit": make_projection(head, 4, project4, xs[0]),
                    "sdot_8bit": make_projection(head, 8, project8, xs[0])}
    matches = dict.fromkeys(native_heads, 0)
    for x in xs:
        ref = head(x).flatten()
        ref[forbidden] = -torch.inf
        reference_id = ref.argmax().item()
        for name, fn in native_heads.items():
            out = fn(x)
            out[forbidden] = -np.inf
            matches[name] += int(reference_id == out.argmax())

    cases = [("fp32", head), *native_heads.items()]
    times = {name: [] for name, _ in cases}
    for trial in range(args.repeats):
        offset = trial % len(cases)
        for name, fn in cases[offset:] + cases[:offset]:
            fn(xs[0])
            times[name].append(timed_sweep(fn, xs))
    fp = statistics.median(times["fp32"])
    def comparison(name):
        ms = statistics.median(times[name])
        return dict(ms_per_projection=ms, ms_saved_vs_fp32=fp-ms, speedup_vs_fp32=fp/ms,
                    greedy_matches=matches[name], greedy_agreement_pct=100*matches[name]/len(xs))
    results = {name: comparison(name) for name in native_heads}
    # Retain the original top-level W4 metrics for consumers of earlier logs.
    w4 = results["sdot_4bit"]
    print(json.dumps(dict(activations=len(xs), fp32_threads=args.threads, sdot_threads=1,
                          fp32_ms=fp, sdot_ms=w4["ms_per_projection"],
                          ms_saved_per_projection=w4["ms_saved_vs_fp32"], head_speedup=w4["speedup_vs_fp32"],
                          greedy_matches=w4["greedy_matches"], greedy_agreement_pct=w4["greedy_agreement_pct"],
                          heads=results, sweep_ms_per_projection={**times, "sdot": times["sdot_4bit"]}), indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="model")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--tokens", type=int, default=32)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--prompt", action="append", help="Repeat to supply your own test prompts")
    args = parser.parse_args()
    if min(args.tokens, args.threads, args.repeats) < 1:
        parser.error("threads, tokens and repeats must be positive")
    if platform.machine().lower() != "aarch64":
        parser.error("Run on the 64-bit Raspberry Pi 5")
    with tempfile.TemporaryDirectory() as temp:
        stub = Path(temp) / "project.cpp"
        lib = Path(temp) / "head.so"
        stub.write_text(WRAPPER)
        subprocess.run(["g++", "-O3", "-std=c++17", "-mcpu=cortex-a76+dotprod", "-shared", "-fPIC",
                        "-Wl,-z,defs", "benchmarks/bcm2712_head.cpp", str(stub), "-o", str(lib)], check=True)
        library = ctypes.CDLL(str(lib))
        for project in (library.project4, library.project8):
            project.argtypes = [ctypes.c_void_p] * 4
            project.restype = None
        run(args, library.project4, library.project8)
