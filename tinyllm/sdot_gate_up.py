"""Python wrapper for the Pi 5 gate_up.so single-token SwiGLU kernel."""
import ctypes
from pathlib import Path

import torch
from torch import nn


class SdotGateUp(nn.Module):
    def __init__(self, block, kernel):
        super().__init__()
        self.kernel = kernel
        self.width = block.gate.out_features
        weights, scales = [], []
        for layer in (block.gate, block.up):
            w = layer.weight()
            if (w.dtype != torch.qint8 or tuple(w.shape) != (self.width, 640)
                    or layer.bias() is not None or w.qscheme() != torch.per_tensor_affine
                    or w.q_zero_point() != 0):
                raise ValueError("SDOT gate/up requires symmetric per-tensor INT8 TinyLLM weights")
            weights.append(w.int_repr())
            scales.append(w.q_scale())
        # [row, gate/up, col] -> [row pair, col strip, row, gate/up, byte]
        tile = torch.stack(weights, dim=1).reshape(self.width // 2, 2, 2, 40, 16)
        self.register_buffer("packed", tile.permute(0, 3, 1, 2, 4).contiguous())
        self.register_buffer("scales", torch.tensor(scales, dtype=torch.float32).repeat(self.width))

    def check_input(self, x):
        if (x.shape != (1, 1, 640) or x.device.type != "cpu" or x.dtype != torch.float32
                or self.packed.device.type != "cpu" or self.scales.device.type != "cpu"
                or self.scales.dtype != torch.float32):
            raise ValueError("SDOT gate/up requires one 640-element CPU FP32 activation")

    def forward(self, x):
        self.check_input(x)
        x = x.contiguous()
        out = x.new_empty((1, 1, self.width))
        self.kernel(self.packed.data_ptr(), self.scales.data_ptr(), x.data_ptr(),
                    out.data_ptr(), torch.get_num_threads())
        return out

    def prepare_down(self, down, kernel):
        w = down.weight()
        if (tuple(w.shape) != (640, self.width) or w.dtype != torch.qint8 or down.bias() is not None
                or w.qscheme() != torch.per_tensor_affine or w.q_zero_point() != 0):
            raise ValueError("Expected symmetric per-tensor INT8 TinyLLM down weights")
        tiles = w.int_repr().reshape(160, 4, self.width // 16, 16).transpose(1, 2).contiguous()
        self.register_buffer("down_weights", tiles)
        self.down_scale = w.q_scale()
        self.feed_kernel = kernel

    def feed_forward(self, x):
        self.check_input(x)
        x = x.contiguous()
        out = x.new_empty((1, 1, 640))
        self.feed_kernel(self.packed.data_ptr(), self.scales.data_ptr(), x.data_ptr(),
                         self.down_weights.data_ptr(), self.down_scale, out.data_ptr())
        return out


def install_gate_up(model, *, fuse_down=False):
    lib = ctypes.CDLL(str(Path(__file__).with_name("gate_up.so")))
    width = model.config.hidden_dim
    if width not in (1536, 1792) or any(block.gate.out_features != width for block in model.layers):
        raise ValueError("SDOT gate/up supports TinyLLM widths 1536 and 1792")
    suffix = "_1536" if width == 1536 else ""
    kernel = getattr(lib, "gate_up" + suffix)
    kernel.argtypes = [ctypes.c_void_p] * 4 + [ctypes.c_int]
    kernel.restype = None
    modules = [SdotGateUp(block, kernel) for block in model.layers]
    if fuse_down:
        feed = getattr(lib, "feed_forward" + suffix)
        feed.argtypes = [ctypes.c_void_p] * 4 + [ctypes.c_float, ctypes.c_void_p]
        feed.restype = None
        for block, module in zip(model.layers, modules):
            module.prepare_down(block.down, feed)
    for block, module in zip(model.layers, modules):
        block.sdot_gate_up = module.eval()
        block.sdot_down = fuse_down
