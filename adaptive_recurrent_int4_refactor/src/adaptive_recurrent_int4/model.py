from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .config import ExperimentConfig
from .layers import BlockAdapter, Linear, RMSNorm, SharedBlock
from .quantization import fake_int4_context


class RecurrentGPT(nn.Module):
    def __init__(self, cfg: ExperimentConfig):
        super().__init__()
        self.cfg = cfg
        model_cfg = cfg.model

        self.tok_emb = nn.Embedding(model_cfg.vocab_size, model_cfg.model_dim)
        self.blocks = nn.ModuleList([
            SharedBlock(
                model_cfg.model_dim,
                model_cfg.num_heads,
                model_cfg.num_kv_heads,
                model_cfg.mlp_mult,
                model_cfg.rope_base,
                model_cfg.qk_gain_init,
            )
            for _ in range(model_cfg.unique_blocks)
        ])

        layers = model_cfg.num_layers
        dim = model_cfg.model_dim
        heads = model_cfg.num_heads
        self.attn_scales = nn.Parameter(torch.ones(layers, dim, dtype=torch.float32))
        self.mlp_scales = nn.Parameter(torch.ones(layers, dim, dtype=torch.float32))
        self.resid_mixes = nn.Parameter(torch.stack((torch.ones(layers, dim), torch.zeros(layers, dim)), dim=1).float())
        self.q_gains = nn.Parameter(torch.zeros(layers, heads, dtype=torch.float32))
        self.skip_weights = nn.Parameter(torch.ones(max(1, layers // 2), dim, dtype=torch.float32))
        self.final_norm = RMSNorm()
        self.lm_head = None if model_cfg.tie_embeddings else Linear(model_cfg.model_dim, model_cfg.vocab_size, bias=False)
        if self.lm_head is not None:
            self.lm_head.weight.data.zero_()
        nn.init.normal_(self.tok_emb.weight, mean=0.0, std=0.25)

    def build_adapter(self, depth: int) -> BlockAdapter:
        return BlockAdapter(
            attn_scale=self.attn_scales[depth],
            mlp_scale=self.mlp_scales[depth],
            resid_mix=self.resid_mixes[depth],
            q_gain=self.q_gains[depth],
        )

    def hidden_states(self, input_ids: Tensor) -> Tensor:
        x = self.tok_emb(input_ids)
        x = F.rms_norm(x, (x.size(-1),))
        x0 = x
        skips: list[Tensor] = []

        total_layers = self.cfg.model.num_layers
        encoder_depth = total_layers // 2
        for depth in range(encoder_depth):
            block = self.blocks[depth % self.cfg.model.unique_blocks]
            x = block(x, x0, self.build_adapter(depth))
            skips.append(x)

        for depth in range(encoder_depth, total_layers):
            if skips:
                skip_idx = min(depth - encoder_depth, self.skip_weights.size(0) - 1)
                x = x + self.skip_weights[skip_idx].to(dtype=x.dtype)[None, None, :] * skips.pop()
            block = self.blocks[depth % self.cfg.model.unique_blocks]
            x = block(x, x0, self.build_adapter(depth))

        return self.final_norm(x)

    def logits_from_hidden(self, hidden: Tensor) -> Tensor:
        if self.cfg.model.tie_embeddings:
            logits_proj = F.linear(hidden, self.tok_emb.weight)
        else:
            assert self.lm_head is not None
            logits_proj = self.lm_head(hidden)
        softcap = self.cfg.model.logit_softcap
        return softcap * torch.tanh(logits_proj / softcap)

    def forward(self, input_ids: Tensor, target_ids: Tensor, use_fake_quant: bool = False) -> tuple[Tensor, Tensor]:
        with fake_int4_context(self, enabled=use_fake_quant, clip_percentile=self.cfg.quantization.fake_int4_clip_percentile):
            hidden = self.hidden_states(input_ids)
            logits = self.logits_from_hidden(hidden)
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)).float(), target_ids.reshape(-1), reduction="mean")
        return loss, hidden.detach()
