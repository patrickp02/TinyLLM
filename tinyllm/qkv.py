"""One dynamic INT8 projection with the original Q, K and V integer weights."""
import torch
from torch import nn
from torch.ao.nn.quantized.dynamic import Linear


class FusedQKV(nn.Module):
    def __init__(self, attention):
        super().__init__()
        layers = (attention.q_proj, attention.k_proj, attention.v_proj)
        weights = [layer.weight() for layer in layers]
        for w, layer in zip(weights, layers):
            if (w.dtype != torch.qint8 or w.qscheme() != torch.per_tensor_affine
                    or w.q_zero_point() != 0 or layer.bias() is not None):
                raise ValueError("Fused QKV requires symmetric per-tensor INT8 weights without bias")
        self.widths = tuple(w.size(0) for w in weights)
        # Keep the backend's ordinary per-tensor dynamic operator. Unit weight
        # scale preserves every integer; restore each projection's scale once.
        integers = torch.cat([w.int_repr() for w in weights])
        combined = torch.quantize_per_tensor(integers.float(), 1., 0, torch.qint8)
        self.linear = Linear(integers.size(1), integers.size(0), bias_=False)
        self.linear.set_weight_bias(combined, None)
        self.register_buffer("scales", torch.cat([torch.full((w.size(0),), w.q_scale(),
                                                              dtype=torch.float32) for w in weights]))

    def forward(self, x):
        return self.linear(x).mul_(self.scales).split(self.widths, dim=-1)


def install_qkv(model, *, retain_originals=False):
    for block in model.layers:
        attn = block.attn
        attn.fused_qkv = FusedQKV(attn).eval()
        if not retain_originals:
            attn.q_proj = attn.k_proj = attn.v_proj = None
