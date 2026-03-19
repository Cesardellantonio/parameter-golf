from __future__ import annotations

import math

import torch
import torch.distributed as dist
import torch.nn.functional as F

from .cache import ContinuousCache
from .config import ExperimentConfig
from .distributed import DistributedContext
from .model import RecurrentGPT


@torch.no_grad()
def eval_validation(
    cfg: ExperimentConfig,
    model: RecurrentGPT,
    ctx: DistributedContext,
    grad_accum_steps: int,
    val_tokens: torch.Tensor,
    base_bytes_lut: torch.Tensor,
    has_leading_space_lut: torch.Tensor,
    is_boundary_token_lut: torch.Tensor,
) -> tuple[float, float]:
    model.eval()
    local_batch_tokens = cfg.training.val_batch_size // (ctx.world_size * grad_accum_steps)
    local_batch_seqs = max(1, local_batch_tokens // cfg.training.train_seq_len)
    total_seqs = (val_tokens.numel() - 1) // cfg.training.train_seq_len
    seq_start = (total_seqs * ctx.rank) // ctx.world_size
    seq_end = (total_seqs * (ctx.rank + 1)) // ctx.world_size

    val_loss_sum = torch.zeros((), device=ctx.device, dtype=torch.float64)
    val_token_count = torch.zeros((), device=ctx.device, dtype=torch.float64)
    val_byte_count = torch.zeros((), device=ctx.device, dtype=torch.float64)

    cache = None
    if cfg.cache.enable_cache_eval:
        cache = ContinuousCache(
            cfg.cache.cache_window,
            cfg.cache.cache_theta,
            cfg.cache.cache_lambda,
            cfg.model.vocab_size,
            ctx.device,
        )

    for s in range(seq_start, seq_end, local_batch_seqs):
        e = min(s + local_batch_seqs, seq_end)
        i0 = s * cfg.training.train_seq_len
        i1 = e * cfg.training.train_seq_len + 1
        chunk = val_tokens[i0:i1].to(device=ctx.device, dtype=torch.int64, non_blocking=True)
        x = chunk[:-1].reshape(-1, cfg.training.train_seq_len)
        y = chunk[1:].reshape(-1, cfg.training.train_seq_len)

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
