"""Inference-only W8/A8 output projection for the Pi 5."""
import ctypes
from pathlib import Path

import torch
from torch import nn


class SdotHead(nn.Module):
    @torch.no_grad()
    def __init__(self, linear, *, library_path=None):
        super().__init__()
        weight = linear.weight.detach()
        if (weight.device.type != "cpu" or weight.dtype != torch.float32 or
                tuple(weight.shape) != (16384, 640) or linear.bias is not None):
            raise ValueError("SDOT requires the 16384 x 640 bias-free FP32 CPU head")
        path = Path(library_path).resolve() if library_path else Path(__file__).with_name("sdot_head.so")
        self._project = ctypes.CDLL(str(path)).project8
        self._project.argtypes = [ctypes.c_void_p] * 4
        self._project.restype = None
        scales = weight.abs().amax(dim=1) / 127
        scales.masked_fill_(scales == 0, 1)
        self.register_buffer("scales", scales)
        self.register_buffer("quantized", (weight / scales[:, None]).round().clamp_(-127, 127).to(torch.int8).contiguous())

    def forward(self, x):
        if (x.device.type != "cpu" or x.dtype != torch.float32 or x.shape[-1] != 640
                or self.scales.dtype != torch.float32 or self.scales.device.type != "cpu"
                or self.quantized.device.type != "cpu"):
            raise ValueError("SDOT requires CPU FP32 inputs of width 640 and CPU weights")
        rows = x.contiguous().reshape(-1, 640)
        logits = x.new_empty((rows.shape[0], 16384))
        w, s = self.quantized.data_ptr(), self.scales.data_ptr()
        for i in range(rows.shape[0]):
            self._project(w, s, rows[i].data_ptr(), logits[i].data_ptr())
        return logits.view(*x.shape[:-1], 16384)
