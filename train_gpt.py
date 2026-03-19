"""
Adaptive recurrent int4 trainer for the Parameter Golf challenge.

This script is an experiment harness first:
- recurrent shared-basis decoder with cheap per-depth adapters
- optional continuous cache during evaluation only
- optional fake-int4 finish and packed-int4 export
- ablation presets, artifact budget enforcement, and submission packaging

Hard stop: keep this file self-contained so it can be copied into a record folder.
"""

from __future__ import annotations

import contextlib
import dataclasses
import datetime as dt
import glob
import io
import json
import math
import os
import random
import re
import shutil
import subprocess
import sys
import time
import uuid
import zlib
from pathlib import Path
from typing import Any, Iterable

try:
    import numpy as np
except ImportError:
    np = None
try:
    import sentencepiece as spm
except ImportError:
    spm = None
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch import Tensor, nn
from torch.nn.parallel import DistributedDataParallel as DDP

RUN_MODES = {"smoke", "ablation", "full"}
ABLATIONS = {
    "baseline_cache",
    "recurrent",
    "recurrent_cache",
    "recurrent_int4_ptq",
    "recurrent_int4_qat",
    "recurrent_int4_qat_cache",
    "recurrent_kv2_fallback",
}
SUBMISSION_TRACKS = {
    "non_record_16mb": "track_non_record_16mb",
    "track_10min_16mb": "track_10min_16mb",
}
CONTROL_NAME_FRAGMENTS = ("scale", "mix", "gain", "skip")


def env_bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    raw = raw.strip().lower()
    if raw in {"1", "true", "yes", "y", "on"}:
        return True
    if raw in {"0", "false", "no", "n", "off"}:
        return False
    raise ValueError(f"{name} must be a boolean-like value, got {raw!r}")


def env_int(name: str, default: int) -> int:
    return int(os.environ.get(name, default))


def env_float(name: str, default: float) -> float:
    return float(os.environ.get(name, default))


def env_present(name: str) -> bool:
    return name in os.environ


def git_output(args: list[str], cwd: Path) -> str:
    try:
        proc = subprocess.run(
            ["git", *args],
            cwd=cwd,
            check=True,
            text=True,
            capture_output=True,
        )
    except Exception:
        return ""
    return proc.stdout.strip()


def require_dependency(name: str, module: Any) -> None:
    if module is None:
        raise RuntimeError(f"{name} is required for this operation; install it before running train_gpt.py")


def slugify(value: str, default: str = "run") -> str:
    value = re.sub(r"[^a-zA-Z0-9._-]+", "_", value).strip("._-").lower()
    return value or default

@dataclasses.dataclass
class H:
    # control plane
    run_mode: str = os.environ.get("RUN_MODE", "full")
    ablation: str = os.environ.get("ABLATION", "recurrent_int4_qat_cache")
    write_submission_package: bool = env_bool("WRITE_SUBMISSION_PACKAGE", False)
    submission_track: str = os.environ.get("SUBMISSION_TRACK", "non_record_16mb")
    artifact_budget_bytes: int = env_int("ARTIFACT_BUDGET_BYTES", 16_000_000)
    promotion_baseline_summary_path: str = os.environ.get("PROMOTION_BASELINE_SUMMARY_PATH", "")
    submission_name: str = os.environ.get("SUBMISSION_NAME", "")
    submission_blurb: str = os.environ.get("SUBMISSION_BLURB", "")
    author: str = os.environ.get("AUTHOR", "")
    github_id: str = os.environ.get("GITHUB_ID", "")

    # data
    data_path: str = os.environ.get("DATA_PATH", "./data/datasets/fineweb10B_sp1024")
    tokenizer_path: str = os.environ.get("TOKENIZER_PATH", "./data/tokenizers/fineweb_1024_bpe.model")
    run_id: str = os.environ.get("RUN_ID", str(uuid.uuid4()))
    seed: int = env_int("SEED", 1337)

    # training
    iterations: int = env_int("ITERATIONS", 12_000)
    warmup_steps: int = env_int("WARMUP_STEPS", 64)
    warmdown_iters: int = env_int("WARMDOWN_ITERS", 1_200)
    train_batch_tokens: int = env_int("TRAIN_BATCH_TOKENS", 524_288)
    train_seq_len: int = env_int("TRAIN_SEQ_LEN", 1024)
    val_batch_size: int = env_int("VAL_BATCH_SIZE", 524_288)
    val_loss_every: int = env_int("VAL_LOSS_EVERY", 500)
    train_log_every: int = env_int("TRAIN_LOG_EVERY", 100)
    max_wallclock_seconds: float = env_float("MAX_WALLCLOCK_SECONDS", 600.0)

    # baseline shape
    num_layers: int = env_int("NUM_LAYERS", 9)

    # recurrent shape
    vocab_size: int = env_int("VOCAB_SIZE", 1024)
    model_dim: int = env_int("MODEL_DIM", 768)
    num_heads: int = env_int("NUM_HEADS", 12)
    num_kv_heads: int = env_int("NUM_KV_HEADS", 1)
    unique_blocks: int = env_int("UNIQUE_BLOCKS", 4)
    repeat_factor: int = env_int("REPEAT_FACTOR", 3)
    mlp_mult: int = env_int("MLP_MULT", 2)
    tie_embeddings: bool = env_bool("TIE_EMBEDDINGS", True)
    rope_base: float = env_float("ROPE_BASE", 10_000.0)
    logit_softcap: float = env_float("LOGIT_SOFTCAP", 30.0)
    qk_gain_init: float = env_float("QK_GAIN_INIT", 1.25)

    # evaluation-time cache
    cache_window: int = env_int("CACHE_WINDOW", 1024)
    cache_theta: float = env_float("CACHE_THETA", 25.0)
    cache_lambda: float = env_float("CACHE_LAMBDA", 0.12)

    # optimization
    matrix_lr: float = env_float("MATRIX_LR", 0.03)
    scalar_lr: float = env_float("SCALAR_LR", 0.002)
    embed_lr: float = env_float("EMBED_LR", 0.04)
    beta1: float = env_float("BETA1", 0.9)
    beta2: float = env_float("BETA2", 0.95)
    adam_eps: float = env_float("ADAM_EPS", 1e-8)
    muon_momentum: float = env_float("MUON_MOMENTUM", 0.95)
    muon_backend_steps: int = env_int("MUON_BACKEND_STEPS", 5)
    grad_clip_norm: float = env_float("GRAD_CLIP_NORM", 1.0)

    # compression-aware training
    qat_start_frac: float = env_float("QAT_START_FRAC", 0.8)
    sparsity_lambda: float = env_float("SPARSITY_LAMBDA", 1e-6)
    fake_int4_clip_percentile: float = env_float("FAKE_INT4_CLIP_PERCENTILE", 99.9)

    # export
    int4_keep_fp16_max_numel: int = env_int("INT4_KEEP_FP16_MAX_NUMEL", 65_536)
    int4_clip_percentile: float = env_float("INT4_CLIP_PERCENTILE", 99.9)

    # derived toggles
    use_recurrent_arch: bool = True
    enable_cache_eval: bool = True
    enable_qat: bool = True
    export_mode: str = "int4"

    # derived paths
    train_files: str = dataclasses.field(init=False)
    val_files: str = dataclasses.field(init=False)

    def __post_init__(self) -> None:
        self.train_files = os.path.join(self.data_path, "fineweb_train_*.bin")
        self.val_files = os.path.join(self.data_path, "fineweb_val_*.bin")
        self.apply_run_mode_presets()
        self.apply_ablation_presets()

    @property
    def effective_layers(self) -> int:
        if self.use_recurrent_arch:
            return self.unique_blocks * self.repeat_factor
        return self.num_layers

    def maybe_set(self, attr: str, value: Any, env_name: str) -> None:
        if not env_present(env_name):
            setattr(self, attr, value)

    def apply_run_mode_presets(self) -> None:
        if self.run_mode == "smoke":
            self.maybe_set("iterations", 8, "ITERATIONS")
            self.maybe_set("warmup_steps", 0, "WARMUP_STEPS")
            self.maybe_set("warmdown_iters", 0, "WARMDOWN_ITERS")
            self.maybe_set("train_batch_tokens", 8_192, "TRAIN_BATCH_TOKENS")
            self.maybe_set("val_batch_size", 8_192, "VAL_BATCH_SIZE")
            self.maybe_set("val_loss_every", 0, "VAL_LOSS_EVERY")
            self.maybe_set("train_log_every", 1, "TRAIN_LOG_EVERY")
            self.maybe_set("max_wallclock_seconds", 0.0, "MAX_WALLCLOCK_SECONDS")
        elif self.run_mode == "ablation":
            self.maybe_set("iterations", 2_000, "ITERATIONS")
            self.maybe_set("warmup_steps", 20, "WARMUP_STEPS")
            self.maybe_set("val_loss_every", 200, "VAL_LOSS_EVERY")
            self.maybe_set("train_log_every", 50, "TRAIN_LOG_EVERY")
        elif self.run_mode == "full":
            return

    def apply_ablation_presets(self) -> None:
        if self.ablation == "baseline_cache":
            self.use_recurrent_arch = False
            self.enable_cache_eval = True
            self.enable_qat = False
            self.export_mode = "raw"
            self.maybe_set("num_layers", 9, "NUM_LAYERS")
            self.maybe_set("model_dim", 512, "MODEL_DIM")
            self.maybe_set("num_heads", 8, "NUM_HEADS")
            self.maybe_set("num_kv_heads", 4, "NUM_KV_HEADS")
            self.maybe_set("mlp_mult", 2, "MLP_MULT")
            self.maybe_set("qk_gain_init", 1.5, "QK_GAIN_INIT")
            self.maybe_set("embed_lr", 0.6, "EMBED_LR")
            self.maybe_set("matrix_lr", 0.04, "MATRIX_LR")
            self.maybe_set("scalar_lr", 0.04, "SCALAR_LR")
            return

        self.use_recurrent_arch = True
        self.maybe_set("unique_blocks", 4, "UNIQUE_BLOCKS")
        self.maybe_set("repeat_factor", 3, "REPEAT_FACTOR")
        self.maybe_set("model_dim", 768, "MODEL_DIM")
        self.maybe_set("num_heads", 12, "NUM_HEADS")
        self.maybe_set("num_kv_heads", 1, "NUM_KV_HEADS")
        self.maybe_set("mlp_mult", 2, "MLP_MULT")

        if self.ablation == "recurrent":
            self.enable_cache_eval = False
            self.enable_qat = False
            self.export_mode = "raw"
        elif self.ablation == "recurrent_cache":
            self.enable_cache_eval = True
            self.enable_qat = False
            self.export_mode = "raw"
        elif self.ablation == "recurrent_int4_ptq":
            self.enable_cache_eval = False
            self.enable_qat = False
            self.export_mode = "int4"
        elif self.ablation == "recurrent_int4_qat":
            self.enable_cache_eval = False
            self.enable_qat = True
            self.export_mode = "int4"
        elif self.ablation == "recurrent_int4_qat_cache":
            self.enable_cache_eval = True
            self.enable_qat = True
            self.export_mode = "int4"
        elif self.ablation == "recurrent_kv2_fallback":
            self.enable_cache_eval = True
            self.enable_qat = True
            self.export_mode = "int4"
            self.maybe_set("num_kv_heads", 2, "NUM_KV_HEADS")

    def to_public_dict(self) -> dict[str, Any]:
        keys = [
            "run_mode",
            "ablation",
            "write_submission_package",
            "submission_track",
            "artifact_budget_bytes",
            "data_path",
            "tokenizer_path",
            "run_id",
            "seed",
            "iterations",
            "warmup_steps",
            "warmdown_iters",
            "train_batch_tokens",
            "train_seq_len",
            "val_batch_size",
            "val_loss_every",
            "train_log_every",
            "max_wallclock_seconds",
            "num_layers",
            "vocab_size",
            "model_dim",
            "num_heads",
            "num_kv_heads",
            "unique_blocks",
            "repeat_factor",
            "mlp_mult",
            "tie_embeddings",
            "rope_base",
            "logit_softcap",
            "qk_gain_init",
            "cache_window",
            "cache_theta",
            "cache_lambda",
            "matrix_lr",
            "scalar_lr",
            "embed_lr",
            "beta1",
            "beta2",
            "adam_eps",
            "muon_momentum",
            "muon_backend_steps",
            "grad_clip_norm",
            "qat_start_frac",
            "sparsity_lambda",
            "fake_int4_clip_percentile",
            "int4_keep_fp16_max_numel",
            "int4_clip_percentile",
            "use_recurrent_arch",
            "enable_cache_eval",
            "enable_qat",
            "export_mode",
        ]
        return {key: getattr(self, key) for key in keys}

def validate_cfg(cfg: H, world_size: int, grad_accum_steps: int) -> None:
    if cfg.run_mode not in RUN_MODES:
        raise ValueError(f"RUN_MODE must be one of {sorted(RUN_MODES)}, got {cfg.run_mode!r}")
    if cfg.ablation not in ABLATIONS:
        raise ValueError(f"ABLATION must be one of {sorted(ABLATIONS)}, got {cfg.ablation!r}")
    if cfg.submission_track not in SUBMISSION_TRACKS:
        raise ValueError(
            f"SUBMISSION_TRACK must be one of {sorted(SUBMISSION_TRACKS)}, got {cfg.submission_track!r}"
        )
    if cfg.model_dim <= 0 or cfg.num_heads <= 0 or cfg.num_kv_heads <= 0:
        raise ValueError("MODEL_DIM, NUM_HEADS, and NUM_KV_HEADS must be positive")
    if cfg.model_dim % cfg.num_heads != 0:
        raise ValueError("MODEL_DIM must be divisible by NUM_HEADS")
    if cfg.num_heads % cfg.num_kv_heads != 0:
        raise ValueError("NUM_HEADS must be divisible by NUM_KV_HEADS")
    if cfg.use_recurrent_arch:
        if cfg.unique_blocks <= 0 or cfg.repeat_factor <= 0:
            raise ValueError("UNIQUE_BLOCKS and REPEAT_FACTOR must be positive for recurrent runs")
    elif cfg.num_layers <= 0:
        raise ValueError("NUM_LAYERS must be positive for baseline runs")
    if cfg.train_seq_len <= 0:
        raise ValueError("TRAIN_SEQ_LEN must be positive")
    denom = world_size * grad_accum_steps * cfg.train_seq_len
    if cfg.train_batch_tokens % denom != 0:
        raise ValueError(
            "TRAIN_BATCH_TOKENS must be divisible by WORLD_SIZE * GRAD_ACCUM_STEPS * TRAIN_SEQ_LEN"
        )
    if cfg.val_batch_size % denom != 0:
        raise ValueError(
            "VAL_BATCH_SIZE must be divisible by WORLD_SIZE * GRAD_ACCUM_STEPS * TRAIN_SEQ_LEN"
        )
    if cfg.enable_cache_eval:
        if cfg.cache_window <= 0:
            raise ValueError("CACHE_WINDOW must be positive when cache eval is enabled")
        if cfg.cache_theta <= 0.0:
            raise ValueError("CACHE_THETA must be positive when cache eval is enabled")
        if cfg.cache_lambda <= 0.0:
            raise ValueError("CACHE_LAMBDA must be positive when cache eval is enabled")
    if cfg.artifact_budget_bytes <= 0:
        raise ValueError("ARTIFACT_BUDGET_BYTES must be positive")
    require_dependency("numpy", np)
    require_dependency("sentencepiece", spm)
    if not Path(cfg.tokenizer_path).is_file():
        raise FileNotFoundError(f"TOKENIZER_PATH does not exist: {cfg.tokenizer_path}")
    train_files = sorted(glob.glob(cfg.train_files))
    val_files = sorted(glob.glob(cfg.val_files))
    if not train_files:
        raise FileNotFoundError(f"No training shards found for pattern: {cfg.train_files}")
    if not val_files:
        raise FileNotFoundError(f"No validation shards found for pattern: {cfg.val_files}")
    if cfg.write_submission_package and not cfg.promotion_baseline_summary_path:
        raise ValueError(
            "WRITE_SUBMISSION_PACKAGE=1 requires PROMOTION_BASELINE_SUMMARY_PATH so candidate gating "
            "can compare against the cache-disabled recurrent baseline"
        )
    if cfg.write_submission_package and cfg.submission_track == "track_10min_16mb":
        raise ValueError(
            "Packaging to track_10min_16mb is intentionally deferred until a reproduced 8xH100 "
            "record run is available; use SUBMISSION_TRACK=non_record_16mb for now"
        )

def zeropower_via_newtonschulz5(g: Tensor, steps: int = 5, eps: float = 1e-7) -> Tensor:
    a, b, c = (3.4445, -4.7750, 2.0315)
    x = g.bfloat16()
    x /= x.norm() + eps
    transposed = g.size(0) > g.size(1)
    if transposed:
        x = x.T
    for _ in range(steps):
        a_mat = x @ x.T
        b_mat = b * a_mat + c * a_mat @ a_mat
        x = a * x + b_mat @ x
    return x.T if transposed else x

class Muon(torch.optim.Optimizer):
    def __init__(self, params: Iterable[Tensor], lr: float, momentum: float = 0.95, backend_steps: int = 5):
        super().__init__(params, dict(lr=lr, momentum=momentum, backend_steps=backend_steps))

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        distributed = dist.is_available() and dist.is_initialized()
        world_size = dist.get_world_size() if distributed else 1
        rank = dist.get_rank() if distributed else 0
        for group in self.param_groups:
            params = group["params"]
            if not params:
                continue
            lr = group["lr"]
            momentum = group["momentum"]
            backend_steps = group["backend_steps"]
            total = sum(int(p.numel()) for p in params)
            flat = torch.zeros(total, device=params[0].device, dtype=torch.bfloat16)
            cur = 0
            for i, p in enumerate(params):
                if p.grad is not None and i % world_size == rank:
                    g = p.grad
                    state = self.state[p]
                    if "momentum_buffer" not in state:
                        state["momentum_buffer"] = torch.zeros_like(g)
                    buf = state["momentum_buffer"]
                    buf.mul_(momentum).add_(g)
                    upd = g.add(buf, alpha=momentum)
                    upd = zeropower_via_newtonschulz5(upd, steps=backend_steps)
                    upd *= max(1.0, upd.size(0) / max(1, upd.size(1))) ** 0.5
                    flat[cur : cur + p.numel()] = upd.reshape(-1)
                cur += p.numel()
            if distributed:
                dist.all_reduce(flat, op=dist.ReduceOp.SUM)
            cur = 0
            for p in params:
                upd = flat[cur : cur + p.numel()].view_as(p).to(dtype=p.dtype)
                p.add_(upd, alpha=-lr)
                cur += p.numel()
        return loss

def load_data_shard(file: Path) -> Tensor:
    require_dependency("numpy", np)
    header = np.fromfile(file, dtype="<i4", count=256)
    if header.size != 256 or int(header[0]) != 20240520 or int(header[1]) != 1:
        raise ValueError(f"unexpected shard header in {file}")
    num_tokens = int(header[2])
    header_bytes = 256 * np.dtype("<i4").itemsize
    tokens_np = np.fromfile(file, dtype="<u2", count=num_tokens, offset=header_bytes)
    if tokens_np.size != num_tokens:
        raise ValueError(f"short read in {file}")
    return torch.from_numpy(tokens_np.astype(np.uint16, copy=False))

class TokenStream:
    def __init__(self, pattern: str):
        self.files = [Path(p) for p in sorted(glob.glob(pattern))]
        if not self.files:
            raise FileNotFoundError(f"no files found for pattern {pattern}")
        self.file_idx = 0
        self.tokens = load_data_shard(self.files[0])
        self.pos = 0

    def _advance_file(self) -> None:
        self.file_idx = (self.file_idx + 1) % len(self.files)
        self.tokens = load_data_shard(self.files[self.file_idx])
        self.pos = 0

    def take(self, n: int) -> Tensor:
        chunks: list[Tensor] = []
        remaining = n
        while remaining > 0:
            available = self.tokens.numel() - self.pos
            if available <= 0:
                self._advance_file()
                continue
            chunk = min(available, remaining)
            chunks.append(self.tokens[self.pos : self.pos + chunk])
            self.pos += chunk
            remaining -= chunk
        return chunks[0] if len(chunks) == 1 else torch.cat(chunks)

class DistributedTokenLoader:
    def __init__(self, pattern: str, rank: int, world_size: int, device: torch.device):
        self.rank = rank
        self.world_size = world_size
        self.device = device
        self.stream = TokenStream(pattern)

    def next_batch(self, global_tokens: int, seq_len: int, grad_accum_steps: int) -> tuple[Tensor, Tensor]:
        local_tokens = global_tokens // (self.world_size * grad_accum_steps)
        per_rank_span = local_tokens + 1
        chunk = self.stream.take(per_rank_span * self.world_size)
        start = self.rank * per_rank_span
        local = chunk[start : start + per_rank_span].to(dtype=torch.int64)
        x = local[:-1].reshape(-1, seq_len)
        y = local[1:].reshape(-1, seq_len)
        return x.to(self.device, non_blocking=True), y.to(self.device, non_blocking=True)

def build_sentencepiece_luts(sp, vocab_size: int, device: torch.device) -> tuple[Tensor, Tensor, Tensor]:
    require_dependency("numpy", np)
    size = max(int(sp.vocab_size()), vocab_size)
    base_bytes_np = np.zeros((size,), dtype=np.int16)
    has_leading_space_np = np.zeros((size,), dtype=np.bool_)
    is_boundary_token_np = np.ones((size,), dtype=np.bool_)
    for token_id in range(int(sp.vocab_size())):
        if sp.is_control(token_id) or sp.is_unknown(token_id) or sp.is_unused(token_id):
            continue
        is_boundary_token_np[token_id] = False
        if sp.is_byte(token_id):
            base_bytes_np[token_id] = 1
            continue
        piece = sp.id_to_piece(token_id)
        if piece.startswith("▁"):
            has_leading_space_np[token_id] = True
            piece = piece[1:]
        base_bytes_np[token_id] = len(piece.encode("utf-8"))
    return (
        torch.tensor(base_bytes_np, dtype=torch.int16, device=device),
        torch.tensor(has_leading_space_np, dtype=torch.bool, device=device),
        torch.tensor(is_boundary_token_np, dtype=torch.bool, device=device),
    )

def load_validation_tokens(pattern: str, seq_len: int) -> Tensor:
    files = [Path(p) for p in sorted(glob.glob(pattern))]
    if not files:
        raise FileNotFoundError(f"no validation files found for pattern {pattern}")
    tokens = torch.cat([load_data_shard(f) for f in files]).contiguous()
    usable = ((tokens.numel() - 1) // seq_len) * seq_len
    if usable <= 0:
        raise ValueError(f"validation split is too short for TRAIN_SEQ_LEN={seq_len}")
    return tokens[: usable + 1]

class RMSNorm(nn.Module):
    def __init__(self, eps: float = 1e-6):
        super().__init__()
        self.eps = eps

    def forward(self, x: Tensor) -> Tensor:
        return F.rms_norm(x, (x.size(-1),), eps=self.eps)

class Linear(nn.Linear):
    def forward(self, x: Tensor) -> Tensor:
        bias = None if self.bias is None else self.bias.to(dtype=x.dtype)
        return F.linear(x, self.weight.to(dtype=x.dtype), bias)

def apply_rotary(x: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
    half = x.size(-1) // 2
    x1, x2 = x[..., :half], x[..., half:]
    return torch.cat((x1 * cos + x2 * sin, x1 * (-sin) + x2 * cos), dim=-1)

class Rotary(nn.Module):
    def __init__(self, dim: int, base: float = 10_000.0):
        super().__init__()
        inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self._cache: dict[tuple[int, str, int, str], tuple[Tensor, Tensor]] = {}

    def forward(self, seq_len: int, device: torch.device, dtype: torch.dtype) -> tuple[Tensor, Tensor]:
        key = (seq_len, device.type, device.index or 0, str(dtype))
        if key not in self._cache:
            t = torch.arange(seq_len, device=device, dtype=self.inv_freq.dtype)
            freqs = torch.outer(t, self.inv_freq.to(device))
            self._cache[key] = (freqs.cos()[None, None], freqs.sin()[None, None])
        cos, sin = self._cache[key]
        return cos.to(dtype=dtype), sin.to(dtype=dtype)

class AttentionCore(nn.Module):
    def __init__(self, dim: int, num_heads: int, num_kv_heads: int, rope_base: float, qk_gain_init: float):
        super().__init__()
        if dim % num_heads != 0:
            raise ValueError("model_dim must be divisible by num_heads")
        if num_heads % num_kv_heads != 0:
            raise ValueError("num_heads must be divisible by num_kv_heads")
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim = dim // num_heads
        kv_dim = num_kv_heads * self.head_dim
        self.c_q = Linear(dim, dim, bias=False)
        self.c_k = Linear(dim, kv_dim, bias=False)
        self.c_v = Linear(dim, kv_dim, bias=False)
        self.proj = Linear(dim, dim, bias=False)
        self.proj.weight.data.zero_()
        self.rotary = Rotary(self.head_dim, base=rope_base)
        self.q_gain_base = nn.Parameter(torch.full((num_heads,), qk_gain_init, dtype=torch.float32))

    def forward(self, x: Tensor, depth_q_gain: Tensor | None = None) -> Tensor:
        bsz, seqlen, dim = x.shape
        q = self.c_q(x).reshape(bsz, seqlen, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.c_k(x).reshape(bsz, seqlen, self.num_kv_heads, self.head_dim).transpose(1, 2)
        v = self.c_v(x).reshape(bsz, seqlen, self.num_kv_heads, self.head_dim).transpose(1, 2)
        q = F.rms_norm(q, (q.size(-1),))
        k = F.rms_norm(k, (k.size(-1),))
        cos, sin = self.rotary(seqlen, x.device, q.dtype)
        q = apply_rotary(q, cos, sin)
        k = apply_rotary(k, cos, sin)
        gain = self.q_gain_base if depth_q_gain is None else (self.q_gain_base + depth_q_gain)
        q = q * gain.to(dtype=q.dtype)[None, :, None, None]
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=(self.num_heads != self.num_kv_heads))
        y = y.transpose(1, 2).contiguous().reshape(bsz, seqlen, dim)
        return self.proj(y)

class MLPCore(nn.Module):
    def __init__(self, dim: int, mlp_mult: int):
        super().__init__()
        hidden = mlp_mult * dim
        self.fc = Linear(dim, hidden, bias=False)
        self.proj = Linear(hidden, dim, bias=False)
        self.proj.weight.data.zero_()

    def forward(self, x: Tensor) -> Tensor:
        x = torch.relu(self.fc(x))
        return self.proj(x.square())

class BlockCore(nn.Module):
    def __init__(self, dim: int, num_heads: int, num_kv_heads: int, mlp_mult: int, rope_base: float, qk_gain_init: float):
        super().__init__()
        self.attn_norm = RMSNorm()
        self.mlp_norm = RMSNorm()
        self.attn = AttentionCore(dim, num_heads, num_kv_heads, rope_base, qk_gain_init)
        self.mlp = MLPCore(dim, mlp_mult)

    def forward(
        self,
        x: Tensor,
        q_gain: Tensor | None = None,
        attn_scale: Tensor | None = None,
        mlp_scale: Tensor | None = None,
    ) -> Tensor:
        attn_out = self.attn(self.attn_norm(x), q_gain)
        if attn_scale is None:
            x = x + attn_out
        else:
            x = x + attn_scale.to(dtype=x.dtype)[None, None, :] * attn_out
        mlp_out = self.mlp(self.mlp_norm(x))
        if mlp_scale is None:
            x = x + mlp_out
        else:
            x = x + mlp_scale.to(dtype=x.dtype)[None, None, :] * mlp_out
        return x

class BaselineGPT(nn.Module):
    def __init__(self, cfg: H):
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.model_dim)
        self.blocks = nn.ModuleList([
            BlockCore(cfg.model_dim, cfg.num_heads, cfg.num_kv_heads, cfg.mlp_mult, cfg.rope_base, cfg.qk_gain_init)
            for _ in range(cfg.num_layers)
        ])
        self.final_norm = RMSNorm()
        self.lm_head = None if cfg.tie_embeddings else Linear(cfg.model_dim, cfg.vocab_size, bias=False)
        if self.lm_head is not None:
            self.lm_head.weight.data.zero_()
        nn.init.normal_(self.tok_emb.weight, mean=0.0, std=0.25)

    def hidden_states(self, input_ids: Tensor) -> Tensor:
        x = self.tok_emb(input_ids)
        x = F.rms_norm(x, (x.size(-1),))
        for block in self.blocks:
            x = block(x)
        return self.final_norm(x)

    def logits_from_hidden(self, hidden: Tensor) -> Tensor:
        if self.cfg.tie_embeddings:
            logits_proj = F.linear(hidden, self.tok_emb.weight)
        else:
            assert self.lm_head is not None
            logits_proj = self.lm_head(hidden)
        return self.cfg.logit_softcap * torch.tanh(logits_proj / self.cfg.logit_softcap)

    def forward(self, input_ids: Tensor, target_ids: Tensor, use_fake_quant: bool = False) -> tuple[Tensor, Tensor]:
        del use_fake_quant
        hidden = self.hidden_states(input_ids)
        logits = self.logits_from_hidden(hidden)
        loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)).float(), target_ids.reshape(-1), reduction="mean")
        return loss, hidden.detach()

class RecurrentGPT(nn.Module):
    def __init__(self, cfg: H):
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.model_dim)
        self.blocks = nn.ModuleList([
            BlockCore(cfg.model_dim, cfg.num_heads, cfg.num_kv_heads, cfg.mlp_mult, cfg.rope_base, cfg.qk_gain_init)
            for _ in range(cfg.unique_blocks)
        ])
        l_count, dim, head_count = cfg.effective_layers, cfg.model_dim, cfg.num_heads
        self.attn_scales = nn.Parameter(torch.ones(l_count, dim, dtype=torch.float32))
        self.mlp_scales = nn.Parameter(torch.ones(l_count, dim, dtype=torch.float32))
        self.resid_mixes = nn.Parameter(torch.stack((torch.ones(l_count, dim), torch.zeros(l_count, dim)), dim=1).float())
        self.q_gains = nn.Parameter(torch.zeros(l_count, head_count, dtype=torch.float32))
        self.skip_weights = nn.Parameter(torch.ones(max(1, l_count // 2), dim, dtype=torch.float32))
        self.final_norm = RMSNorm()
        self.lm_head = None if cfg.tie_embeddings else Linear(cfg.model_dim, cfg.vocab_size, bias=False)
        if self.lm_head is not None:
            self.lm_head.weight.data.zero_()
        nn.init.normal_(self.tok_emb.weight, mean=0.0, std=0.25)

    def _adapter(self, depth: int) -> dict[str, Tensor]:
        return {
            "attn_scale": self.attn_scales[depth],
            "mlp_scale": self.mlp_scales[depth],
            "resid_mix": self.resid_mixes[depth],
            "q_gain": self.q_gains[depth],
        }

    def hidden_states(self, input_ids: Tensor) -> Tensor:
        x = self.tok_emb(input_ids)
        x = F.rms_norm(x, (x.size(-1),))
        x0 = x
        skips: list[Tensor] = []
        total = self.cfg.effective_layers
        enc = total // 2
        for depth in range(enc):
            adapter = self._adapter(depth)
            mix = adapter["resid_mix"].to(dtype=x.dtype)
            x = mix[0][None, None, :] * x + mix[1][None, None, :] * x0
            block = self.blocks[depth % self.cfg.unique_blocks]
            x = block(x, q_gain=adapter["q_gain"], attn_scale=adapter["attn_scale"], mlp_scale=adapter["mlp_scale"])
            skips.append(x)
        for depth in range(enc, total):
            if skips:
                skip_idx = min(depth - enc, self.skip_weights.size(0) - 1)
                x = x + self.skip_weights[skip_idx].to(dtype=x.dtype)[None, None, :] * skips.pop()
            adapter = self._adapter(depth)
            mix = adapter["resid_mix"].to(dtype=x.dtype)
            x = mix[0][None, None, :] * x + mix[1][None, None, :] * x0
            block = self.blocks[depth % self.cfg.unique_blocks]
            x = block(x, q_gain=adapter["q_gain"], attn_scale=adapter["attn_scale"], mlp_scale=adapter["mlp_scale"])
        return self.final_norm(x)

    def logits_from_hidden(self, hidden: Tensor) -> Tensor:
        if self.cfg.tie_embeddings:
            logits_proj = F.linear(hidden, self.tok_emb.weight)
        else:
            assert self.lm_head is not None
            logits_proj = self.lm_head(hidden)
        return self.cfg.logit_softcap * torch.tanh(logits_proj / self.cfg.logit_softcap)

    def forward(self, input_ids: Tensor, target_ids: Tensor, use_fake_quant: bool = False) -> tuple[Tensor, Tensor]:
        with fake_int4_context(self, enabled=use_fake_quant, clip_percentile=self.cfg.fake_int4_clip_percentile):
            hidden = self.hidden_states(input_ids)
            logits = self.logits_from_hidden(hidden)
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)).float(), target_ids.reshape(-1), reduction="mean")
        return loss, hidden.detach()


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

def fake_int4_context(model: nn.Module, enabled: bool, clip_percentile: float):
    return _FakeQuantPatcher(model, enabled=enabled, clip_percentile=clip_percentile)

class ContinuousCache:
    def __init__(self, window: int, theta: float, lam: float, vocab_size: int, device: torch.device):
        self.window = int(window)
        self.theta = float(theta)
        self.lam = float(lam)
        self.vocab_size = int(vocab_size)
        self.device = device
        self.keys: list[Tensor] = []
        self.targets: list[Tensor] = []

    def reset(self) -> None:
        self.keys.clear()
        self.targets.clear()

    def mix(self, base_logits: Tensor, hidden: Tensor) -> Tensor:
        if self.lam <= 0.0 or not self.keys:
            flat_logits = base_logits.reshape(-1, base_logits.size(-1)).float()
            return F.log_softmax(flat_logits, dim=-1)
        k = torch.cat(self.keys, dim=0)
        t = torch.cat(self.targets, dim=0)
        q = hidden.reshape(-1, hidden.size(-1))
        attn = self.theta * (q @ F.normalize(k, dim=-1).T)
        attn = attn.float()
        p_cache = torch.zeros(q.size(0), self.vocab_size, device=q.device, dtype=torch.float32)
        p_cache.scatter_add_(1, t[None, :].expand(q.size(0), -1), F.softmax(attn, dim=-1))
        p_base = F.softmax(base_logits.reshape(-1, base_logits.size(-1)).float(), dim=-1)
        p = (1.0 - self.lam) * p_base + self.lam * p_cache.clamp_min(1e-9)
        return torch.log(p.clamp_min(1e-9))

    def update(self, hidden: Tensor, targets: Tensor) -> None:
        h = F.normalize(hidden.reshape(-1, hidden.size(-1)).detach(), dim=-1)
        t = targets.reshape(-1).detach()
        self.keys.append(h)
        self.targets.append(t)
        total = sum(x.size(0) for x in self.targets)
        while total > self.window:
            drop = min(total - self.window, self.targets[0].size(0))
            self.keys[0] = self.keys[0][drop:]
            self.targets[0] = self.targets[0][drop:]
            if self.targets[0].numel() == 0:
                self.keys.pop(0)
                self.targets.pop(0)
            total = sum(x.size(0) for x in self.targets)


@torch.no_grad()
def eval_val(
    cfg: H,
    model: nn.Module,
    rank: int,
    world_size: int,
    device: torch.device,
    grad_accum_steps: int,
    val_tokens: Tensor,
    base_bytes_lut: Tensor,
    has_leading_space_lut: Tensor,
    is_boundary_token_lut: Tensor,
) -> tuple[float, float]:
    model.eval()
    local_batch_tokens = cfg.val_batch_size // (world_size * grad_accum_steps)
    local_batch_seqs = local_batch_tokens // cfg.train_seq_len
    total_seqs = (val_tokens.numel() - 1) // cfg.train_seq_len
    seq_start = (total_seqs * rank) // world_size
    seq_end = (total_seqs * (rank + 1)) // world_size
    val_loss_sum = torch.zeros((), device=device, dtype=torch.float64)
    val_token_count = torch.zeros((), device=device, dtype=torch.float64)
    val_byte_count = torch.zeros((), device=device, dtype=torch.float64)
    cache = (
        ContinuousCache(cfg.cache_window, cfg.cache_theta, cfg.cache_lambda, cfg.vocab_size, device)
        if cfg.enable_cache_eval
        else None
    )

    for start_seq in range(seq_start, seq_end, local_batch_seqs):
        end_seq = min(start_seq + local_batch_seqs, seq_end)
        i0 = start_seq * cfg.train_seq_len
        i1 = end_seq * cfg.train_seq_len + 1
        chunk = val_tokens[i0:i1].to(device=device, dtype=torch.int64, non_blocking=True)
        x = chunk[:-1].reshape(-1, cfg.train_seq_len)
        y = chunk[1:].reshape(-1, cfg.train_seq_len)

        hidden = model.hidden_states(x)
        logits = model.logits_from_hidden(hidden)
        if cache is not None:
            log_probs = cache.mix(logits, hidden)
            cache.update(hidden, y)
            nll = -log_probs.gather(1, y.reshape(-1, 1)).sum()
        else:
            nll = F.cross_entropy(logits.reshape(-1, logits.size(-1)).float(), y.reshape(-1), reduction="sum")
        val_loss_sum += nll.to(torch.float64)
        val_token_count += float(y.numel())
        tgt = y.reshape(-1)
        prev = x.reshape(-1)
        token_bytes = base_bytes_lut[tgt].to(dtype=torch.int16)
        token_bytes += (has_leading_space_lut[tgt] & ~is_boundary_token_lut[prev]).to(dtype=torch.int16)
        val_byte_count += token_bytes.to(torch.float64).sum()

    if dist.is_available() and dist.is_initialized():
        dist.all_reduce(val_loss_sum, op=dist.ReduceOp.SUM)
        dist.all_reduce(val_token_count, op=dist.ReduceOp.SUM)
        dist.all_reduce(val_byte_count, op=dist.ReduceOp.SUM)
    val_loss = val_loss_sum / val_token_count
    bits_per_token = val_loss.item() / math.log(2.0)
    tokens_per_byte = val_token_count.item() / val_byte_count.item()
    model.train()
    return float(val_loss.item()), float(bits_per_token * tokens_per_byte)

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


def quantize_state_dict_int4(state_dict: dict[str, Tensor], cfg: H) -> dict[str, object]:
    quantized: dict[str, Tensor] = {}
    scales: dict[str, Tensor] = {}
    shapes: dict[str, tuple[int, ...]] = {}
    fp16_passthrough: dict[str, Tensor] = {}
    dtype_tags: dict[str, str] = {}
    for name, tensor in state_dict.items():
        t = tensor.detach().cpu().contiguous()
        if not t.is_floating_point() or t.numel() <= cfg.int4_keep_fp16_max_numel or t.ndim != 2:
            fp16_passthrough[name] = t.half() if t.is_floating_point() else t
            dtype_tags[name] = str(t.dtype).replace("torch.", "")
            shapes[name] = tuple(t.shape)
            continue
        q, s = quantize_rowwise_int4(t, cfg.int4_clip_percentile)
        quantized[name] = pack_int4(q)
        scales[name] = s
        shapes[name] = tuple(t.shape)
        dtype_tags[name] = str(t.dtype).replace("torch.", "")
    return {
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
        numel = math.prod(shape)
        q = unpack_int4(packed, numel).view(*shape)
        s = obj["scales"][name]
        out[name] = (q.float() * s.view(shape[0], 1)).to(dtype=getattr(torch, obj["dtype_tags"][name]))
    for name, tensor in obj["fp16_passthrough"].items():
        out[name] = tensor.to(dtype=getattr(torch, obj["dtype_tags"][name]))
    return out


def serialize_quantized_state(obj: dict[str, object]) -> bytes:
    buf = io.BytesIO()
    torch.save(obj, buf)
    return zlib.compress(buf.getvalue(), level=9)


def serialize_raw_state_dict(state_dict: dict[str, Tensor]) -> bytes:
    buf = io.BytesIO()
    torch.save(state_dict, buf)
    return zlib.compress(buf.getvalue(), level=9)


def export_state_dict(state_dict: dict[str, Tensor], cfg: H) -> tuple[bytes, dict[str, Tensor], str]:
    if cfg.export_mode == "int4":
        quantized_obj = quantize_state_dict_int4(state_dict, cfg)
        blob = serialize_quantized_state(quantized_obj)
        restored = dequantize_state_dict_int4(
            torch.load(io.BytesIO(zlib.decompress(blob)), map_location="cpu")
        )
        return blob, restored, "int4_zlib"
    blob = serialize_raw_state_dict(state_dict)
    restored = torch.load(io.BytesIO(zlib.decompress(blob)), map_location="cpu")
    return blob, restored, "raw_zlib"


def set_seed(seed: int) -> None:
    random.seed(seed)
    if np is not None:
        np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def build_model(cfg: H) -> nn.Module:
    if cfg.use_recurrent_arch:
        return RecurrentGPT(cfg)
    return BaselineGPT(cfg)


def cast_model_parameters(model: nn.Module) -> None:
    for name, p in model.named_parameters():
        if p.ndim < 2 or any(fragment in name for fragment in CONTROL_NAME_FRAGMENTS):
            p.data = p.data.float()


def lr_for(step: int, cfg: H, base_lr: float) -> float:
    if step < cfg.warmup_steps:
        return base_lr * (step + 1) / max(1, cfg.warmup_steps)
    if cfg.warmdown_iters > 0 and step > cfg.iterations - cfg.warmdown_iters:
        frac = (step - (cfg.iterations - cfg.warmdown_iters)) / max(1, cfg.warmdown_iters)
        return base_lr * max(0.05, 1.0 - frac)
    return base_lr


def apply_lrs(opts: list[torch.optim.Optimizer], cfg: H, step: int) -> None:
    base_lrs = [cfg.embed_lr, cfg.matrix_lr, cfg.scalar_lr]
    for opt, base_lr in zip(opts, base_lrs):
        for group in opt.param_groups:
            group["lr"] = lr_for(step, cfg, base_lr)


def compression_regularizer(model: nn.Module) -> Tensor:
    reg = torch.zeros((), device=next(model.parameters()).device)
    for name, p in model.named_parameters():
        if p.ndim == 2 and "tok_emb" not in name:
            reg = reg + p.abs().mean()
    return reg


def relevant_env_for_command(cfg: H) -> dict[str, Any]:
    keys = [
        "RUN_ID",
        "RUN_MODE",
        "ABLATION",
        "WRITE_SUBMISSION_PACKAGE",
        "SUBMISSION_TRACK",
        "ARTIFACT_BUDGET_BYTES",
        "PROMOTION_BASELINE_SUMMARY_PATH",
        "DATA_PATH",
        "TOKENIZER_PATH",
        "VOCAB_SIZE",
        "NUM_LAYERS",
        "MODEL_DIM",
        "NUM_HEADS",
        "NUM_KV_HEADS",
        "UNIQUE_BLOCKS",
        "REPEAT_FACTOR",
        "MLP_MULT",
        "ITERATIONS",
        "TRAIN_BATCH_TOKENS",
        "TRAIN_SEQ_LEN",
        "VAL_BATCH_SIZE",
        "VAL_LOSS_EVERY",
        "MAX_WALLCLOCK_SECONDS",
        "CACHE_WINDOW",
        "CACHE_THETA",
        "CACHE_LAMBDA",
        "QAT_START_FRAC",
        "SPARSITY_LAMBDA",
        "INT4_KEEP_FP16_MAX_NUMEL",
        "INT4_CLIP_PERCENTILE",
    ]
    out: dict[str, Any] = {}
    for key in keys:
        if key in os.environ:
            out[key] = os.environ[key]
    if "RUN_MODE" not in out:
        out["RUN_MODE"] = cfg.run_mode
    if "ABLATION" not in out:
        out["ABLATION"] = cfg.ablation
    return out


def build_repro_command(cfg: H, nproc_per_node: int) -> str:
    env_map = relevant_env_for_command(cfg)
    ordered = [f"{key}={env_map[key]}" for key in sorted(env_map)]
    return " \\\n".join(ordered + [f"torchrun --standalone --nproc_per_node={nproc_per_node} train_gpt.py"])


def maybe_load_baseline_bpb(summary_path: str) -> float | None:
    if not summary_path:
        return None
    path = Path(summary_path)
    if not path.is_file():
        raise FileNotFoundError(f"PROMOTION_BASELINE_SUMMARY_PATH does not exist: {summary_path}")
    data = json.loads(path.read_text(encoding="utf-8"))
    for key in ("final_val_bpb", "val_bpb", "roundtrip_val_bpb"):
        if key in data:
            return float(data[key])
    raise ValueError(f"Could not find a baseline bpb metric in {summary_path}")


def build_submission_blurb(summary: dict[str, Any], cfg: H) -> str:
    if cfg.submission_blurb:
        return cfg.submission_blurb
    arch = summary["architecture"]
    return (
        f"{summary['ablation']} run using the adaptive recurrent int4 trainer; "
        f"arch={arch} artifact={summary['artifact_kind']} cache_eval={int(cfg.enable_cache_eval)} "
        f"score is the final roundtrip metric under the {cfg.artifact_budget_bytes:,}-byte cap."
    )


def generate_submission_readme(summary: dict[str, Any], cfg: H) -> str:
    date_str = dt.datetime.utcnow().strftime("%Y-%m-%d")
    track_note = "non-record" if cfg.submission_track == "non_record_16mb" else "record"
    config_lines = [
        f"- Layout: `VOCAB_SIZE={cfg.vocab_size} MODEL_DIM={cfg.model_dim} NUM_HEADS={cfg.num_heads} NUM_KV_HEADS={cfg.num_kv_heads}`",
        f"- Depth: `ARCH={summary['architecture']} NUM_LAYERS={cfg.num_layers} UNIQUE_BLOCKS={cfg.unique_blocks} REPEAT_FACTOR={cfg.repeat_factor}`",
        f"- Tied output/input embeddings: `TIE_EMBEDDINGS={int(cfg.tie_embeddings)}`",
        f"- Batching: `TRAIN_BATCH_TOKENS={cfg.train_batch_tokens} TRAIN_SEQ_LEN={cfg.train_seq_len}`",
        f"- Export: `EXPORT_MODE={cfg.export_mode} ENABLE_QAT={int(cfg.enable_qat)}`",
        f"- Eval cache: `ENABLE_CACHE_EVAL={int(cfg.enable_cache_eval)} CACHE_WINDOW={cfg.cache_window} CACHE_THETA={cfg.cache_theta} CACHE_LAMBDA={cfg.cache_lambda}`",
    ]
    metrics_lines = [
        f"- Pre-export eval: `val_loss:{summary['pre_export_val_loss']:.4f}`, `val_bpb:{summary['pre_export_val_bpb']:.4f}`",
        f"- Post-export roundtrip eval: `val_loss:{summary['final_val_loss']:.4f}`, `val_bpb:{summary['final_val_bpb']:.4f}`",
        f"- Exact printed metric: `final_{summary['artifact_kind']}_roundtrip_exact val_bpb:{summary['final_val_bpb']:.8f}`",
        f"- Train time: `{int(summary['training_time_ms'])}ms`",
        f"- Serialized model artifact: `{summary['bytes_model']} bytes`",
        f"- Code size: `{summary['bytes_code']} bytes`",
        f"- Total submission size: `{summary['bytes_total']} bytes`",
    ]
    if summary["peak_memory_allocated_mib"] is not None:
        metrics_lines.append(
            f"- Peak memory: `{summary['peak_memory_allocated_mib']} MiB allocated`, "
            f"`{summary['peak_memory_reserved_mib']} MiB reserved`"
        )
    command_block = build_repro_command(cfg, summary["world_size"])
    return "\n".join(
        [
            f"This {track_note} run captures `{summary['name']}`.",
            "",
            "Trainer changes in this snapshot:",
            "- current repository `train_gpt.py` snapshot copied into the record folder",
            "- adaptive recurrent decoder / ablation harness controlled through env vars",
            "- submission packaging gated by artifact budget and recurrent-baseline comparison",
            f"- generated on `{date_str}`",
            "",
            "Configuration:",
            *config_lines,
            "",
            "Command (track-relevant params):",
            "```bash",
            command_block,
            "```",
            "",
            "Key metrics (from `train.log`):",
            *metrics_lines,
            "",
            "Included files:",
            "- `train_gpt.py` (code snapshot used for the run)",
            "- `train.log` (exact training log from this run)",
            "- `submission.json` (leaderboard metadata)",
            "- `README.md` (run summary and reproduction command)",
        ]
    )


def write_submission_package(
    repo_root: Path,
    cfg: H,
    summary: dict[str, Any],
    log_path: Path,
) -> Path:
    track_folder = SUBMISSION_TRACKS[cfg.submission_track]
    root = repo_root / "records" / track_folder
    run_name = cfg.submission_name or summary["name"]
    folder_name = f"{dt.datetime.utcnow().strftime('%Y-%m-%d')}_{slugify(run_name)}"
    package_dir = root / folder_name
    suffix = 1
    while package_dir.exists():
        package_dir = root / f"{folder_name}_{suffix}"
        suffix += 1
    package_dir.mkdir(parents=True, exist_ok=False)

    snapshot_path = package_dir / "train_gpt.py"
    shutil.copy2(repo_root / "train_gpt.py", snapshot_path)
    shutil.copy2(log_path, package_dir / "train.log")

    readme = generate_submission_readme(summary, cfg)
    (package_dir / "README.md").write_text(readme + "\n", encoding="utf-8")

    payload = {
        "author": cfg.author,
        "github_id": cfg.github_id,
        "name": summary["name"],
        "blurb": build_submission_blurb(summary, cfg),
        "date": dt.datetime.utcnow().replace(microsecond=0).isoformat() + "Z",
        "val_loss": summary["final_val_loss"],
        "val_bpb": summary["final_val_bpb"],
        "bytes_total": summary["bytes_total"],
        "bytes_code": summary["bytes_code"],
    }
    (package_dir / "submission.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return package_dir


def parameter_groups(model: nn.Module) -> tuple[list[Tensor], list[Tensor], list[Tensor]]:
    embed_params: list[Tensor] = []
    matrix_params: list[Tensor] = []
    scalar_params: list[Tensor] = []
    for name, p in model.named_parameters():
        if "tok_emb" in name:
            embed_params.append(p)
        elif p.ndim == 2:
            matrix_params.append(p)
        else:
            scalar_params.append(p)
    return embed_params, matrix_params, scalar_params


def main() -> None:
    cfg = H()
    repo_root = Path(__file__).resolve().parent
    distributed = "RANK" in os.environ and "WORLD_SIZE" in os.environ
    rank = int(os.environ.get("RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    grad_accum_steps = max(1, 8 // world_size)

    validate_cfg(cfg, world_size, grad_accum_steps)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for this trainer")
    device = torch.device("cuda", local_rank)
    torch.cuda.set_device(device)
    if distributed:
        dist.init_process_group(backend="nccl", device_id=device)
        dist.barrier()
    master = rank == 0

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    from torch.backends.cuda import enable_cudnn_sdp, enable_flash_sdp, enable_math_sdp, enable_mem_efficient_sdp

    enable_flash_sdp(True)
    enable_math_sdp(False)
    enable_mem_efficient_sdp(False)
    enable_cudnn_sdp(False)

    set_seed(cfg.seed + rank)
    logs_dir = repo_root / "logs"
    if master:
        logs_dir.mkdir(parents=True, exist_ok=True)
        log_path = logs_dir / f"{slugify(cfg.run_id, 'run')}.train.log"
    else:
        log_path = None

    def log0(msg: str) -> None:
        if not master:
            return
        print(msg, flush=True)
        assert log_path is not None
        with log_path.open("a", encoding="utf-8") as handle:
            handle.write(msg + "\n")

    git_sha = git_output(["rev-parse", "HEAD"], repo_root)
    author = cfg.author or git_output(["config", "user.name"], repo_root) or "Unknown"
    github_id = cfg.github_id or git_output(["config", "github.user"], repo_root)
    if not github_id:
        remote_url = git_output(["remote", "get-url", "origin"], repo_root)
        match = re.search(r"[:/]([^/]+)/parameter-golf(?:\.git)?$", remote_url)
        github_id = match.group(1) if match else "unknown"
    cfg.author = author
    cfg.github_id = github_id

    loader = DistributedTokenLoader(cfg.train_files, rank, world_size, device)
    val_tokens = load_validation_tokens(cfg.val_files, cfg.train_seq_len)
    sp = spm.SentencePieceProcessor(model_file=cfg.tokenizer_path)
    base_bytes_lut, has_leading_space_lut, is_boundary_token_lut = build_sentencepiece_luts(sp, cfg.vocab_size, device)

    base_model = build_model(cfg).to(device).bfloat16()
    cast_model_parameters(base_model)

    embed_params, matrix_params, scalar_params = parameter_groups(base_model)
    opt_embed = torch.optim.Adam(
        [{"params": embed_params}],
        lr=cfg.embed_lr,
        betas=(cfg.beta1, cfg.beta2),
        eps=cfg.adam_eps,
        fused=True,
    )
    opt_matrix = Muon(matrix_params, lr=cfg.matrix_lr, momentum=cfg.muon_momentum, backend_steps=cfg.muon_backend_steps)
    opt_scalar = torch.optim.Adam(
        scalar_params,
        lr=cfg.scalar_lr,
        betas=(cfg.beta1, cfg.beta2),
        eps=cfg.adam_eps,
        fused=True,
    )
    optimizers = [opt_embed, opt_matrix, opt_scalar]

    model = DDP(base_model, device_ids=[local_rank], broadcast_buffers=False) if distributed else base_model
    n_params = sum(int(p.numel()) for p in base_model.parameters())

    if master:
        log0(f"run_id:{cfg.run_id}")
        log0(f"git_sha:{git_sha}")
        log0(f"run_mode:{cfg.run_mode} ablation:{cfg.ablation}")
        log0(f"structured_config_json:{json.dumps(cfg.to_public_dict(), sort_keys=True)}")
        log0(f"repro_command_json:{json.dumps({'command': build_repro_command(cfg, world_size)})}")
        log0(f"model_params:{n_params}")
        log0(
            f"architecture:{'recurrent' if cfg.use_recurrent_arch else 'baseline'} "
            f"effective_layers:{cfg.effective_layers} unique_blocks:{cfg.unique_blocks} repeat_factor:{cfg.repeat_factor}"
        )
        log0(
            f"cache_eval:{int(cfg.enable_cache_eval)} cache_window:{cfg.cache_window} "
            f"cache_theta:{cfg.cache_theta} cache_lambda:{cfg.cache_lambda}"
        )
        log0(
            f"shape:vocab={cfg.vocab_size} dim={cfg.model_dim} heads={cfg.num_heads} "
            f"kv_heads={cfg.num_kv_heads} mlp_mult={cfg.mlp_mult}"
        )

    training_time_ms = 0.0
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    stop_after_step: int | None = None
    pre_export_val_loss = math.nan
    pre_export_val_bpb = math.nan

    for step in range(cfg.iterations + 1):
        last_step = step == cfg.iterations or (stop_after_step is not None and step >= stop_after_step)
        should_validate = last_step or (cfg.val_loss_every > 0 and step % cfg.val_loss_every == 0)
        if should_validate:
            torch.cuda.synchronize()
            training_time_ms += 1000.0 * (time.perf_counter() - t0)
            val_loss, val_bpb = eval_val(
                cfg,
                base_model,
                rank,
                world_size,
                device,
                grad_accum_steps,
                val_tokens,
                base_bytes_lut,
                has_leading_space_lut,
                is_boundary_token_lut,
            )
            pre_export_val_loss, pre_export_val_bpb = val_loss, val_bpb
            log0(
                f"step:{step}/{cfg.iterations} val_loss:{val_loss:.4f} val_bpb:{val_bpb:.4f} "
                f"train_time:{training_time_ms:.0f}ms"
            )
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            if last_step:
                break

        apply_lrs(optimizers, cfg, step)
        qat_on = cfg.enable_qat and (step / max(1, cfg.iterations)) >= cfg.qat_start_frac
        for opt in optimizers:
            opt.zero_grad(set_to_none=True)
        train_loss_acc = 0.0
        for micro in range(grad_accum_steps):
            x, y = loader.next_batch(cfg.train_batch_tokens, cfg.train_seq_len, grad_accum_steps)
            ctx = model.no_sync() if distributed and micro < grad_accum_steps - 1 else contextlib.nullcontext()
            with ctx:
                loss, _hidden = model(x, y, use_fake_quant=qat_on)
                loss = loss / grad_accum_steps
                if cfg.sparsity_lambda > 0 and cfg.export_mode == "int4":
                    loss = loss + cfg.sparsity_lambda * compression_regularizer(base_model)
                loss.backward()
                train_loss_acc += float(loss.detach().item())
        if cfg.grad_clip_norm > 0:
            torch.nn.utils.clip_grad_norm_(base_model.parameters(), cfg.grad_clip_norm)
        for opt in optimizers:
            opt.step()
        if master and step % cfg.train_log_every == 0:
            log0(f"step:{step}/{cfg.iterations} train_loss:{train_loss_acc:.5f} qat:{int(qat_on)}")
        if stop_after_step is None and cfg.max_wallclock_seconds > 0:
            elapsed = training_time_ms / 1000.0 + (time.perf_counter() - t0)
            est_next = elapsed + max(0.0, elapsed / max(1, step + 1))
            if est_next >= cfg.max_wallclock_seconds:
                stop_after_step = step + 1

    state = {k: v.detach().cpu() for k, v in base_model.state_dict().items()}
    blob, restored, artifact_kind = export_state_dict(state, cfg)
    code_bytes = (repo_root / "train_gpt.py").read_bytes()
    bytes_model = len(blob)
    bytes_code = len(code_bytes)
    bytes_total = bytes_model + bytes_code
    log0(
        f"export_{artifact_kind}:model_bytes:{bytes_model} code_bytes:{bytes_code} "
        f"total_bytes:{bytes_total} budget_bytes:{cfg.artifact_budget_bytes}"
    )

    rt_model = build_model(cfg).to(device)
    rt_model.load_state_dict(restored, strict=True)
    rt_model = rt_model.to(device).bfloat16()
    cast_model_parameters(rt_model)
    rt_loss, rt_bpb = eval_val(
        cfg,
        rt_model,
        rank,
        world_size,
        device,
        grad_accum_steps,
        val_tokens,
        base_bytes_lut,
        has_leading_space_lut,
        is_boundary_token_lut,
    )
    log0(f"final_{artifact_kind}_roundtrip_exact val_loss:{rt_loss:.8f} val_bpb:{rt_bpb:.8f}")

    peak_alloc = None
    peak_reserved = None
    if torch.cuda.is_available():
        peak_alloc = torch.cuda.max_memory_allocated() // 1024 // 1024
        peak_reserved = torch.cuda.max_memory_reserved() // 1024 // 1024
        log0(f"peak memory allocated:{peak_alloc}MiB reserved:{peak_reserved}MiB")

    within_budget = bytes_total <= cfg.artifact_budget_bytes
    within_wallclock = cfg.max_wallclock_seconds <= 0 or training_time_ms <= 1000.0 * cfg.max_wallclock_seconds
    baseline_bpb = maybe_load_baseline_bpb(cfg.promotion_baseline_summary_path) if master else None
    beats_baseline = baseline_bpb is None or rt_bpb < baseline_bpb

    name = cfg.submission_name or f"{cfg.ablation}_{cfg.run_id}"
    summary = {
        "name": name,
        "run_id": cfg.run_id,
        "run_mode": cfg.run_mode,
        "ablation": cfg.ablation,
        "git_sha": git_sha,
        "author": cfg.author,
        "github_id": cfg.github_id,
        "architecture": "recurrent" if cfg.use_recurrent_arch else "baseline",
        "world_size": world_size,
        "model_params": n_params,
        "effective_layers": cfg.effective_layers,
        "artifact_kind": artifact_kind,
        "bytes_model": bytes_model,
        "bytes_code": bytes_code,
        "bytes_total": bytes_total,
        "artifact_budget_bytes": cfg.artifact_budget_bytes,
        "within_budget": within_budget,
        "training_time_ms": training_time_ms,
        "completed_within_cap": within_wallclock,
        "pre_export_val_loss": pre_export_val_loss,
        "pre_export_val_bpb": pre_export_val_bpb,
        "final_val_loss": rt_loss,
        "final_val_bpb": rt_bpb,
        "roundtrip_val_bpb": rt_bpb,
        "peak_memory_allocated_mib": peak_alloc,
        "peak_memory_reserved_mib": peak_reserved,
        "command": build_repro_command(cfg, world_size),
        "baseline_reference_bpb": baseline_bpb,
        "beats_recurrent_baseline": beats_baseline,
    }
    if master:
        summary_path = logs_dir / f"{slugify(cfg.run_id, 'run')}.summary.json"
        summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        log0(f"summary_json:{summary_path}")

        package_reason = ""
        can_package = within_budget and within_wallclock and beats_baseline
        if not within_budget:
            package_reason = "artifact budget exceeded"
        elif not within_wallclock:
            package_reason = "wallclock cap exceeded"
        elif not beats_baseline:
            package_reason = "did not beat recurrent baseline reference"
        if cfg.write_submission_package and can_package:
            assert log_path is not None
            package_dir = write_submission_package(repo_root, cfg, summary, log_path)
            log0(f"submission_package:{package_dir}")
        elif cfg.write_submission_package:
            log0(f"submission_package_skipped:{package_reason}")

        log0(f"candidate_gate:within_budget={int(within_budget)} within_wallclock={int(within_wallclock)} beats_baseline={int(beats_baseline)}")

    artifact_error: Exception | None = None
    if not within_budget:
        artifact_error = RuntimeError(
            f"Artifact total {bytes_total} exceeds budget {cfg.artifact_budget_bytes}"
        )

    if distributed:
        dist.barrier()
        dist.destroy_process_group()

    if artifact_error is not None:
        raise artifact_error


if __name__ == "__main__":
    main()
