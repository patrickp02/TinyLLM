"""KV-cached generation and portable inference bundles."""
from copy import deepcopy
import json
import math
from pathlib import Path

import torch

from .model import ModelConfig, Transformer
from .tokenizer import TextTokenizer


def select_int8_backend():
    engines = torch.backends.quantized.supported_engines
    engine = next((x for x in ("x86", "fbgemm", "onednn", "qnnpack") if x in engines), None)
    if engine is None:
        raise RuntimeError("This PyTorch build has no supported dynamic INT8 CPU backend")
    torch.backends.quantized.engine = engine


def transformer_linears(model):
    # The embedding and output projection share their floating point weight.
    return [(name, module) for name, module in model.named_modules()
            if isinstance(module, torch.nn.Linear) and name != "lm_head"]


def quantize_cpu(model, *, inplace=False):
    from torch.ao.quantization import default_dynamic_qconfig, quantize_dynamic

    select_int8_backend()
    if not inplace:
        model = deepcopy(model)
    mapping = {name: default_dynamic_qconfig for name, _ in transformer_linears(model)}
    return quantize_dynamic(model.cpu().float().eval(), qconfig_spec=mapping, dtype=torch.qint8, inplace=True)


def load_int8_model(cfg, weights):
    from torch.ao.nn.quantized.dynamic import Linear

    select_int8_backend()
    with torch.device("meta"):
        model = Transformer(cfg)
    for name, layer in transformer_linears(model):
        path, attr = name.rsplit(".", 1)
        setattr(model.get_submodule(path), attr, Linear(layer.in_features, layer.out_features, bias_=False))
    model.load_state_dict(weights, assign=True)
    model.lm_head.weight = model.embed.weight
    model.reset_rotary_cache()
    return model


def load_bundle(path, device="cpu", int8=False, *, sdot_head=False, sdot_gate_up=False, sdot_down=False,
                fused_qkv=False):
    device = torch.device(device)
    root = Path(path)
    tokenizer = TextTokenizer(root / "tokenizer.json")
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    dtype = manifest["dtype"]
    if manifest["format_version"] != 1 or dtype not in {"fp32", "fp16", "int8"}:
        raise ValueError("Unsupported inference bundle format")
    if manifest["tokenizer_sha256"] != tokenizer.fingerprint:
        raise ValueError("Tokenizer fingerprint does not match inference bundle")
    cfg = ModelConfig(**manifest["model_config"])
    if cfg.vocab_size != tokenizer.vocab_size:
        raise ValueError("Bundle model and tokenizer vocabulary sizes differ")
    if (int8 or dtype == "int8") and device.type != "cpu":
        raise ValueError("Dynamic INT8 inference requires CPU")
    if sdot_head and device.type != "cpu":
        raise ValueError("The Pi SDOT output head requires CPU inference")
    if (sdot_gate_up or sdot_down) and not (int8 or dtype == "int8"):
        raise ValueError("Use --int8 for SDOT gate/up on a float bundle")
    weights = torch.load(root / "model.pt", map_location="cpu", weights_only=True, mmap=True)
    if dtype == "int8":
        model = load_int8_model(cfg, weights)
    else:
        model = Transformer.from_weights(cfg, weights)
        model.to(device=device, dtype=torch.float16 if device.type == "cuda" else torch.float32)
        # Module dtype conversion also casts buffers. Keep RoPE in FP32.
        if model.rope_cos.dtype != torch.float32 or model.rope_cos.device != model.embed.weight.device:
            model.reset_rotary_cache()
        if int8:
            model = quantize_cpu(model, inplace=True)
    if sdot_head:
        from .sdot import SdotHead
        model.lm_head = SdotHead(model.lm_head)
    if sdot_gate_up or sdot_down:
        from .sdot_gate_up import install_gate_up
        install_gate_up(model, fuse_down=sdot_down)
    if fused_qkv:
        if not (int8 or dtype == "int8"):
            raise ValueError("Use --int8 for fused QKV on a float bundle")
        from .qkv import install_qkv
        install_qkv(model)
    return model.eval(), tokenizer


def sample(logits, temperature=0.8, top_k=40, top_p=0.9):
    if not math.isfinite(temperature) or temperature < 0 or not 0 < top_p <= 1 or top_k < 0:
        raise ValueError("Require finite temperature >= 0, top_k >= 0, and 0 < top_p <= 1")
    if temperature == 0:
        return logits.argmax(dim=-1, keepdim=True)
    indices = None
    if 0 < top_k < logits.size(-1):
        logits, indices = torch.topk(logits, top_k)
    elif top_p < 1:
        logits, indices = logits.sort(descending=True)
    logits = logits.float()
    logits = (logits - logits.amax(dim=-1, keepdim=True)) / temperature
    if top_p < 1:
        remove = logits.softmax(-1).cumsum(-1) > top_p
        remove[:, 1:] = remove[:, :-1].clone()
        remove[:, 0] = False
        logits.masked_fill_(remove, -torch.inf)
    chosen = torch.multinomial(logits.softmax(-1), num_samples=1)
    return chosen if indices is None else indices.gather(1, chosen)


@torch.inference_mode()
def generate(model, prompt, stop_ids, max_new_tokens=160, temperature=0.8, top_k=40, top_p=0.9,
             forbidden_ids=(), *, on_token=None):
    if not prompt or max_new_tokens < 1:
        raise ValueError("Need a nonempty prompt and positive max_new_tokens")
    device = model.embed.weight.device
    if len(prompt) >= model.config.max_seq_len:
        raise ValueError("Prompt must leave space for a response")
    limit = min(max_new_tokens, model.config.max_seq_len - len(prompt))
    tokens = torch.tensor([prompt], dtype=torch.long, device=device)
    forbidden = torch.as_tensor(list(forbidden_ids), dtype=torch.long, device=device)
    cache = model.make_cache(tokens.size(0), len(prompt) + limit - 1)
    logits, _, _ = model(tokens, cache=cache, use_cache=True, last_only=True)
    output = []
    for i in range(limit):
        scores = logits[:, -1]
        scores.index_fill_(1, forbidden, -torch.inf)
        token = sample(scores, temperature, top_k, top_p)
        value = token.item()
        if value in stop_ids:
            break
        output.append(value)
        if on_token is not None:
            on_token(value)
        if i + 1 < limit:
            logits, _, _ = model(token, cache=cache, use_cache=True, last_only=True)
    return output


def chat_prompt(tokenizer, messages, max_prompt_tokens):
    # Drop oldest complete user/assistant turns; preserve the system message.
    messages = list(messages)
    while True:
        ids, _ = tokenizer.conversation(messages, generation_prompt=True)
        if len(ids) <= max_prompt_tokens:
            return messages, ids
        start = int(bool(messages) and messages[0]["role"] == "system")
        if len(messages) - start <= 1:
            raise ValueError("Your latest message is too long for the remaining context")
        del messages[start:start + 2]
