"""Decoder-only transformer, implemented directly with PyTorch layers."""
from dataclasses import asdict, dataclass
import json
import math

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint


@dataclass
class ModelConfig:
    vocab_size: int = 16384
    dim: int = 640
    n_layers: int = 20
    n_heads: int = 10
    n_kv_heads: int = 2
    hidden_dim: int = 1792
    max_seq_len: int = 1024
    rope_theta: float = 10000.0
    norm_eps: float = 1e-5

    def __post_init__(self):
        for key in ("vocab_size", "dim", "n_layers", "n_heads", "n_kv_heads", "hidden_dim", "max_seq_len"):
            if getattr(self, key) <= 0:
                raise ValueError(f"{key} must be positive")
        if self.dim % self.n_heads or self.n_heads % self.n_kv_heads:
            raise ValueError("dim must divide into heads; query heads must divide into KV groups")
        if (self.dim // self.n_heads) % 2:
            raise ValueError("RoPE requires an even head dimension")

    @classmethod
    def load(cls, path):
        with open(path, encoding="utf-8") as f:
            return cls(**json.load(f))

    def to_dict(self):
        return asdict(self)


class RMSNorm(nn.Module):
    def __init__(self, dim, eps):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x):
        z = x.float()
        return (z * torch.rsqrt(z.square().mean(-1, keepdim=True) + self.eps)).to(x.dtype) * self.weight


def rotate(x, cos, sin):
    a, b = x.float().chunk(2, dim=-1)
    return torch.cat((a * cos - b * sin, b * cos + a * sin), dim=-1).to(x.dtype)


@dataclass
class KVCache:
    layers: list[tuple[torch.Tensor, torch.Tensor]]
    length: int = 0

    @property
    def capacity(self):
        return self.layers[0][0].size(-2)


class Attention(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.head_dim = cfg.dim // cfg.n_heads
        self.n_heads, self.n_kv_heads = cfg.n_heads, cfg.n_kv_heads
        self.q_proj = nn.Linear(cfg.dim, cfg.dim, bias=False)
        self.k_proj = nn.Linear(cfg.dim, cfg.n_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(cfg.dim, cfg.n_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(cfg.dim, cfg.dim, bias=False)
        self.fused_qkv = None

    def forward(self, x, cos, sin, mask=None, causal=False, cache=None, use_cache=False, cache_position=None):
        b, t, _ = x.shape
        if self.fused_qkv is None:
            q, k, v = self.q_proj(x), self.k_proj(x), self.v_proj(x)
        else:
            q, k, v = self.fused_qkv(x)
        q = q.view(b, t, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(b, t, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = v.view(b, t, self.n_kv_heads, self.head_dim).transpose(1, 2)
        q, k = rotate(q, cos, sin), rotate(k, cos, sin)
        if cache_position is not None:
            end = cache_position + t
            keys, values = cache
            keys[:, :, cache_position:end].copy_(k)
            values[:, :, cache_position:end].copy_(v)
            k, v = keys[:, :, :end], values[:, :, :end]
        elif cache is not None:
            k, v = torch.cat((cache[0], k), dim=2), torch.cat((cache[1], v), dim=2)
        new_cache = (k, v) if use_cache else None
        groups = self.n_heads // self.n_kv_heads
        if q.is_cuda:
            y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, is_causal=causal, enable_gqa=groups > 1)
        elif t == 1 and groups > 1:
            # For one token, the query heads in each group can share a single KV head.
            grouped = q.reshape(b, self.n_kv_heads, groups, self.head_dim)
            y = F.scaled_dot_product_attention(grouped, k, v).reshape(b, self.n_heads, 1, self.head_dim)
        else:
            if groups > 1:
                k, v = k.repeat_interleave(groups, dim=1), v.repeat_interleave(groups, dim=1)
            y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, is_causal=causal)
        return self.o_proj(y.transpose(1, 2).contiguous().view(b, t, -1)), new_cache


class Block(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.attn_norm = RMSNorm(cfg.dim, cfg.norm_eps)
        self.attn = Attention(cfg)
        self.ffn_norm = RMSNorm(cfg.dim, cfg.norm_eps)
        self.gate = nn.Linear(cfg.dim, cfg.hidden_dim, bias=False)
        self.up = nn.Linear(cfg.dim, cfg.hidden_dim, bias=False)
        self.down = nn.Linear(cfg.hidden_dim, cfg.dim, bias=False)
        self.sdot_gate_up = None
        self.sdot_down = False

    def forward(self, x, cos, sin, **attention_args):
        a, cache = self.attn(self.attn_norm(x), cos, sin, **attention_args)
        x = x + a
        z = self.ffn_norm(x)
        if self.sdot_gate_up is not None and z.shape[:2] == (1, 1):
            if self.sdot_down:
                return x + self.sdot_gate_up.feed_forward(z), cache
            hidden = self.sdot_gate_up(z)
        else:
            hidden = F.silu(self.gate(z)) * self.up(z)
        return x + self.down(hidden), cache


class Transformer(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.config = cfg
        self.gradient_checkpointing = False
        self.embed = nn.Embedding(cfg.vocab_size, cfg.dim)
        self.layers = nn.ModuleList([Block(cfg) for _ in range(cfg.n_layers)])
        self.norm = RMSNorm(cfg.dim, cfg.norm_eps)
        self.lm_head = nn.Linear(cfg.dim, cfg.vocab_size, bias=False)
        self.lm_head.weight = self.embed.weight
        self.reset_rotary_cache()
        self.apply(self._init)
        for name, p in self.named_parameters():
            if name.endswith(("o_proj.weight", "down.weight")):
                nn.init.normal_(p, std=0.02 / math.sqrt(2 * cfg.n_layers))

    def reset_rotary_cache(self):
        cfg, device = self.config, self.embed.weight.device
        half = cfg.dim // cfg.n_heads // 2
        freq = 1.0 / cfg.rope_theta ** (torch.arange(half, device=device, dtype=torch.float32) / half)
        positions = torch.arange(cfg.max_seq_len, device=device, dtype=torch.float32)
        angles = torch.outer(positions, freq)
        self.register_buffer("rope_cos", angles.cos()[None, None], persistent=False)
        self.register_buffer("rope_sin", angles.sin()[None, None], persistent=False)

    @classmethod
    def from_weights(cls, cfg, weights):
        with torch.device("meta"):
            model = cls(cfg)
        model.load_state_dict(weights, assign=True)
        # Assignment creates two Parameter objects even when their saved storage is shared.
        model.lm_head.weight = model.embed.weight
        model.reset_rotary_cache()
        return model

    @staticmethod
    def _init(module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, std=0.02)

    def num_parameters(self):
        return sum(p.numel() for p in self.parameters())

    def make_cache(self, batch_size, capacity):
        """Allocate compact KV buffers for a fixed batch and context length."""
        cfg = self.config
        if not 0 < capacity <= cfg.max_seq_len or batch_size < 1:
            raise ValueError("Invalid KV cache capacity or batch size")
        weight = self.embed.weight
        dtype = torch.get_autocast_dtype(weight.device.type) if torch.is_autocast_enabled(weight.device.type) else weight.dtype
        shape = (cfg.n_layers, 2, batch_size, cfg.n_kv_heads, capacity, cfg.dim // cfg.n_heads)
        buffers = torch.empty(shape, device=weight.device, dtype=dtype)
        return KVCache([tuple(pair) for pair in buffers])

    def forward(self, tokens, targets=None, cache=None, use_cache=False, last_only=False, *,
                loss_only=False, target_positions=None):
        fixed_cache = cache if isinstance(cache, KVCache) else None
        if fixed_cache is not None:
            if not use_cache:
                raise ValueError("A preallocated KV cache requires use_cache=True")
            past = fixed_cache.length
            limit = fixed_cache.capacity
        else:
            past = 0 if cache is None else cache[0][0].size(2)
            limit = self.config.max_seq_len
        t = tokens.size(1)
        end = past + t
        if t == 0 or end > limit:
            raise ValueError("Input is empty or exceeds the configured context window")
        if self.training and (cache is not None or use_cache):
            raise ValueError("KV caching is for evaluation only")
        if loss_only and targets is None:
            raise ValueError("loss_only requires targets")
        if target_positions is not None and (not loss_only or last_only):
            raise ValueError("Target positions require loss_only=True with last_only disabled")
        cos, sin = self.rope_cos[:, :, past:end], self.rope_sin[:, :, past:end]
        causal = past == 0 and t > 1
        mask = None
        if past and t > 1:
            positions = torch.arange(end, device=tokens.device)
            mask = positions[None, :] <= positions[past:][:, None]
        x, next_cache = self.embed(tokens), []
        layer_caches = fixed_cache.layers if fixed_cache is not None else cache
        cache_position = past if fixed_cache is not None else None
        for i, layer in enumerate(self.layers):
            if self.gradient_checkpointing and self.training:
                x = checkpoint(lambda z, block=layer: block(z, cos, sin, causal=causal)[0],
                               x, use_reentrant=False, preserve_rng_state=False)
            else:
                layer_cache = None if layer_caches is None else layer_caches[i]
                x, kv = layer(x, cos, sin, mask=mask, causal=causal, cache=layer_cache,
                              use_cache=use_cache and fixed_cache is None,
                              cache_position=cache_position)
                if kv is not None:
                    next_cache.append(kv)
        if fixed_cache is not None:
            fixed_cache.length = end
            next_cache = fixed_cache
        if last_only:
            x = x[:, -1:]
        elif target_positions is not None:
            x = x.flatten(0, 1).index_select(0, target_positions)
        logits = self.lm_head(self.norm(x))
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.reshape(-1, self.config.vocab_size).float(), targets.reshape(-1),
                                   ignore_index=-100, reduction="sum" if loss_only else "mean")
        return None if loss_only else logits, loss, next_cache if use_cache else None


if __name__ == "__main__":
    model = Transformer(ModelConfig())
    print(f"Parameters: {model.num_parameters():,}")
