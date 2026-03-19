from __future__ import annotations

import glob
from pathlib import Path

import numpy as np
import torch
from torch import Tensor

from .data import load_data_shard

try:
    import sentencepiece as spm
except ImportError:
    spm = None


def build_sentencepiece_luts(tokenizer_path: str, vocab_size: int, device: torch.device) -> tuple[Tensor, Tensor, Tensor]:
    if spm is None:
        raise RuntimeError("sentencepiece is required for tokenizer-aware evaluation")
    sp = spm.SentencePieceProcessor(model_file=tokenizer_path)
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
    return tokens[: usable + 1]
