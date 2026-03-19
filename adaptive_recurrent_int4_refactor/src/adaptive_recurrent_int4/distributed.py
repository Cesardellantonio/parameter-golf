from __future__ import annotations

import dataclasses
import os

import torch
import torch.distributed as dist


@dataclasses.dataclass
class DistributedContext:
    rank: int
    world_size: int
    local_rank: int
    distributed: bool
    device: torch.device

    @property
    def master(self) -> bool:
        return self.rank == 0


def init_distributed() -> DistributedContext:
    distributed = "RANK" in os.environ and "WORLD_SIZE" in os.environ
    rank = int(os.environ.get("RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))

    if torch.cuda.is_available():
        device = torch.device("cuda", local_rank)
        torch.cuda.set_device(device)
        if distributed:
            dist.init_process_group(backend="nccl", device_id=device)
            dist.barrier()
    else:
        device = torch.device("cpu")
        if distributed:
            raise RuntimeError("Distributed execution requires CUDA in this package")

    return DistributedContext(
        rank=rank,
        world_size=world_size,
        local_rank=local_rank,
        distributed=distributed,
        device=device,
    )


def cleanup_distributed(ctx: DistributedContext) -> None:
    if ctx.distributed and dist.is_initialized():
        dist.barrier()
        dist.destroy_process_group()
