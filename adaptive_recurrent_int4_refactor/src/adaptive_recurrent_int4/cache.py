from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor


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
        flat_logits = base_logits.reshape(-1, base_logits.size(-1))
        if self.lam <= 0.0 or not self.keys:
            return F.log_softmax(flat_logits, dim=-1)

        k = torch.cat(self.keys, dim=0)
        t = torch.cat(self.targets, dim=0)
        q = hidden.reshape(-1, hidden.size(-1))
        attn = self.theta * (q @ F.normalize(k, dim=-1).T)
        attn = attn.float()
        p_cache = torch.zeros(q.size(0), self.vocab_size, device=q.device, dtype=torch.float32)
        p_cache.scatter_add_(1, t[None, :].expand(q.size(0), -1), F.softmax(attn, dim=-1))
        p_base = F.softmax(flat_logits.float(), dim=-1)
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
