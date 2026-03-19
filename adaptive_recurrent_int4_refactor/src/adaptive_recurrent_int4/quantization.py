from __future__ import annotations

import contextlib
import io
import zlib

import numpy as np
import torch
from torch import Tensor, nn

from .config import ExperimentConfig
from .layers import Linear


class _FakeQuantPatcher:
    def __init__(self, model: nn.Module, enabled: bool, clip_percentile: float):
        self.model = model
        self.enabled = enabled
        self.clip_q = clip_percentile / 100.0
        self._originals: list[tuple[nn.Parameter, Tensor]] = []

    def _fake_quant_weight(self, w: Tensor) -> Tensor:
        if w.ndim != 2:
            return w
        t = w.float()
        clip_abs = torch.quantile(t.abs(), self.clip_q, dim=1, keepdim=True).clamp_min(1e-6)
        scale = clip_abs / 7.0
        q = torch.clamp(torch.round(t / scale), -7, 7)
        deq = q * scale
        return w + (deq.to(dtype=w.dtype) - w).detach()

    def __enter__(self):
        if not self.enabled:
            return self
        with torch.no_grad():
            for mod in self.model.modules():
                if isinstance(mod, Linear):
                    self._originals.append((mod.weight, mod.weight.data))
                    mod.weight.data = self._fake_quant_weight(mod.weight.data)
        return self

    def __exit__(self, exc_type, exc, tb):
        if not self.enabled:
            return False
        with torch.no_grad():
            for p, orig in self._originals:
                p.data = orig
        self._originals.clear()
        return False


@contextlib.contextmanager
def fake_int4_context(model: nn.Module, enabled: bool, clip_percentile: float):
    patcher = _FakeQuantPatcher(model, enabled=enabled, clip_percentile=clip_percentile)
    patcher.__enter__()
    try:
        yield patcher
    finally:
        patcher.__exit__(None, None, None)


def pack_int4(q: Tensor) -> Tensor:
    u = (q + 8).to(torch.uint8).reshape(-1)
    if u.numel() % 2 == 1:
        u = torch.cat([u, torch.zeros(1, dtype=torch.uint8)])
    lo = u[0::2]
    hi = u[1::2]
    return (lo | (hi << 4)).contiguous()


def unpack_int4(packed: Tensor, numel: int) -> Tensor:
    u = packed.reshape(-1)
    out = torch.empty(u.numel() * 2, dtype=torch.int8)
    out[0::2] = (u & 0x0F).to(torch.int8) - 8
    out[1::2] = ((u >> 4) & 0x0F).to(torch.int8) - 8
    return out[:numel]


def quantize_rowwise_int4(t: Tensor, clip_percentile: float) -> tuple[Tensor, Tensor]:
    t32 = t.float().contiguous()
    if t32.ndim != 2:
        raise ValueError("rowwise int4 quantization expects a 2D tensor")
    clip_abs = torch.quantile(t32.abs(), clip_percentile / 100.0, dim=1).clamp_min(1e-6)
    scale = clip_abs / 7.0
    q = torch.clamp(torch.round(t32 / scale[:, None]), -7, 7).to(torch.int8).contiguous()
    return q, scale.to(torch.float16).contiguous()


def quantize_state_dict_int4(state_dict: dict[str, Tensor], cfg: ExperimentConfig) -> dict[str, object]:
    quantized: dict[str, Tensor] = {}
    scales: dict[str, Tensor] = {}
    shapes: dict[str, tuple[int, ...]] = {}
    fp16_passthrough: dict[str, Tensor] = {}
    dtype_tags: dict[str, str] = {}

    for name, tensor in state_dict.items():
        t = tensor.detach().cpu().contiguous()
        if not t.is_floating_point() or t.numel() <= cfg.quantization.int4_keep_fp16_max_numel or t.ndim != 2:
            fp16_passthrough[name] = t.half() if t.is_floating_point() else t
            dtype_tags[name] = str(t.dtype).replace("torch.", "")
            shapes[name] = tuple(t.shape)
            continue
        q, s = quantize_rowwise_int4(t, cfg.quantization.int4_clip_percentile)
        quantized[name] = pack_int4(q)
        scales[name] = s
        shapes[name] = tuple(t.shape)
        dtype_tags[name] = str(t.dtype).replace("torch.", "")

    return {
        "mode": "int4",
        "quantized": quantized,
        "scales": scales,
        "shapes": shapes,
        "fp16_passthrough": fp16_passthrough,
        "dtype_tags": dtype_tags,
    }


def dequantize_state_dict_int4(obj: dict[str, object]) -> dict[str, Tensor]:
    out: dict[str, Tensor] = {}
    for name, packed in obj["quantized"].items():
        shape = tuple(obj["shapes"][name])
        q = unpack_int4(packed, int(np.prod(shape))).view(*shape)
        s = obj["scales"][name]
        out[name] = (q.float() * s.view(shape[0], 1)).to(dtype=getattr(torch, obj["dtype_tags"][name]))
    for name, t in obj["fp16_passthrough"].items():
        out[name] = t.to(dtype=getattr(torch, obj["dtype_tags"][name]))
    return out


def serialize_quantized_state(obj: dict[str, object]) -> bytes:
    buf = io.BytesIO()
    torch.save(obj, buf)
    return zlib.compress(buf.getvalue(), level=9)


def deserialize_quantized_state(blob: bytes) -> dict[str, object]:
    return torch.load(io.BytesIO(zlib.decompress(blob)), map_location="cpu")
