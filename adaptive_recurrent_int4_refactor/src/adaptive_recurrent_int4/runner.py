from __future__ import annotations

import argparse
import contextlib
import dataclasses
import json
import time
from pathlib import Path

import torch
from torch.nn.parallel import DistributedDataParallel as DDP

from .config import ExperimentConfig
from .data import DistributedTokenLoader
from .distributed import cleanup_distributed, init_distributed
from .evaluation import eval_validation
from .export import compute_export_result, make_promotion_decision, restore_model_from_blob, write_submission_package
from .model import RecurrentGPT
from .optim import Muon
from .tokenizer_eval import build_sentencepiece_luts, load_validation_tokens
from .utils import count_parameters, ensure_dir, lr_for, set_seed, write_json


@dataclasses.dataclass
class RunArtifacts:
    log_path: Path
    summary_path: Path


def apply_learning_rates(cfg: ExperimentConfig, optimizers: list[torch.optim.Optimizer], step: int) -> None:
    bases = [cfg.optimization.embed_lr, cfg.optimization.matrix_lr, cfg.optimization.scalar_lr]
    for opt, base in zip(optimizers, bases):
        for group in opt.param_groups:
            group["lr"] = lr_for(
                step,
                cfg.training.warmup_steps,
                cfg.training.iterations,
                cfg.training.warmdown_iters,
                base,
            )


def compression_regularizer(model: RecurrentGPT) -> torch.Tensor:
    reg = torch.zeros((), device=model.tok_emb.weight.device)
    for name, p in model.named_parameters():
        if p.ndim == 2 and "tok_emb" not in name:
            reg = reg + p.abs().mean()
    return reg


def build_model_and_optimizers(cfg: ExperimentConfig, device: torch.device):
    base_model = RecurrentGPT(cfg).to(device)
    if device.type == "cuda":
        base_model = base_model.bfloat16()
    for name, p in base_model.named_parameters():
        if p.ndim < 2 or any(k in name for k in ("scale", "mix", "gain", "skip")):
            p.data = p.data.float()

    matrix_params, scalar_params = [], []
    for name, p in base_model.named_parameters():
        if "tok_emb" in name:
            continue
        if p.ndim == 2:
            matrix_params.append(p)
        else:
            scalar_params.append(p)

    opt_embed = torch.optim.Adam(
        [{"params": [base_model.tok_emb.weight]}],
        lr=cfg.optimization.embed_lr,
        betas=(cfg.optimization.beta1, cfg.optimization.beta2),
        eps=cfg.optimization.adam_eps,
        fused=(device.type == "cuda"),
    )
    opt_matrix = Muon(
        matrix_params,
        lr=cfg.optimization.matrix_lr,
        momentum=cfg.optimization.muon_momentum,
        backend_steps=cfg.optimization.muon_backend_steps,
    )
    opt_scalar = torch.optim.Adam(
        scalar_params,
        lr=cfg.optimization.scalar_lr,
        betas=(cfg.optimization.beta1, cfg.optimization.beta2),
        eps=cfg.optimization.adam_eps,
        fused=(device.type == "cuda"),
    )
    return base_model, [opt_embed, opt_matrix, opt_scalar]


def make_artifact_paths(run_id: str) -> RunArtifacts:
    logs = ensure_dir("logs")
    return RunArtifacts(
        log_path=logs / f"{run_id}.train.log",
        summary_path=logs / f"{run_id}.summary.json",
    )


def main(cfg: ExperimentConfig) -> None:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--print-config", action="store_true")
    args, _ = parser.parse_known_args()
    if args.print_config:
        print(json.dumps(dataclasses.asdict(cfg), indent=2))
        return

    ctx = init_distributed()
    try:
        if ctx.device.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
        set_seed(cfg.training.seed + ctx.rank)

        artifacts = make_artifact_paths(cfg.training.run_id)

        def log0(message: str) -> None:
            if not ctx.master:
                return
            print(message, flush=True)
            with artifacts.log_path.open("a", encoding="utf-8") as handle:
                handle.write(message + "\n")

        loader = DistributedTokenLoader(cfg.data.train_files, ctx.rank, ctx.world_size, ctx.device)
        val_tokens = load_validation_tokens(cfg.data.val_files, cfg.training.train_seq_len)
        base_bytes_lut, has_leading_space_lut, is_boundary_token_lut = build_sentencepiece_luts(
            cfg.data.tokenizer_path,
            cfg.model.vocab_size,
            ctx.device,
        )
        base_model, optimizers = build_model_and_optimizers(cfg, ctx.device)
        model = DDP(base_model, device_ids=[ctx.local_rank], broadcast_buffers=False) if ctx.distributed else base_model
        grad_accum_steps = max(1, 8 // ctx.world_size)

        training_time_ms = 0.0
        if ctx.device.type == "cuda":
            torch.cuda.synchronize()
        start = time.perf_counter()
        stop_after_step = None
        last_val_loss = None
        last_val_bpb = None

        log0(f"model_params:{count_parameters(base_model)}")
        log0(f"ablation:{cfg.ablation} export_mode:{cfg.export.export_mode} cache_eval:{int(cfg.cache.enable_cache_eval)} qat:{int(cfg.quantization.enable_qat)}")

        for step in range(cfg.training.iterations + 1):
            last_step = step == cfg.training.iterations or (stop_after_step is not None and step >= stop_after_step)
            should_validate = last_step or (cfg.training.val_loss_every > 0 and step % cfg.training.val_loss_every == 0)

            if should_validate:
                if ctx.device.type == "cuda":
                    torch.cuda.synchronize()
                training_time_ms += 1000.0 * (time.perf_counter() - start)
                last_val_loss, last_val_bpb = eval_validation(
                    cfg,
                    base_model,
                    ctx,
                    grad_accum_steps,
                    val_tokens,
                    base_bytes_lut,
                    has_leading_space_lut,
                    is_boundary_token_lut,
                )
                log0(f"step:{step}/{cfg.training.iterations} val_loss:{last_val_loss:.8f} val_bpb:{last_val_bpb:.8f} train_time_ms:{training_time_ms:.3f}")
                if ctx.device.type == "cuda":
                    torch.cuda.synchronize()
                start = time.perf_counter()
                if last_step:
                    break

            apply_learning_rates(cfg, optimizers, step)
            qat_on = cfg.quantization.enable_qat and (step / max(1, cfg.training.iterations)) >= cfg.quantization.qat_start_frac
            for opt in optimizers:
                opt.zero_grad(set_to_none=True)
            train_loss_acc = 0.0

            for micro in range(grad_accum_steps):
                x, y = loader.next_batch(cfg.training.train_batch_tokens, cfg.training.train_seq_len, grad_accum_steps)
                sync_ctx = model.no_sync() if ctx.distributed and micro < grad_accum_steps - 1 else contextlib.nullcontext()
                with sync_ctx:
                    loss, _ = model(x, y, use_fake_quant=qat_on)
                    loss = loss / grad_accum_steps
                    if cfg.quantization.sparsity_lambda > 0 and cfg.export.export_mode == "int4":
                        loss = loss + cfg.quantization.sparsity_lambda * compression_regularizer(base_model)
                    loss.backward()
                    train_loss_acc += float(loss.detach().item())

            if cfg.optimization.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(base_model.parameters(), cfg.optimization.grad_clip)
            for opt in optimizers:
                opt.step()

            if ctx.master and step % cfg.training.train_log_every == 0:
                log0(f"step:{step}/{cfg.training.iterations} train_loss:{train_loss_acc:.6f} qat:{int(qat_on)}")

            if stop_after_step is None and cfg.training.max_wallclock_seconds > 0:
                elapsed = training_time_ms / 1000.0 + (time.perf_counter() - start)
                est_next = elapsed + max(0.0, elapsed / max(1, step + 1))
                if est_next >= cfg.training.max_wallclock_seconds:
                    stop_after_step = step + 1

        export_result = compute_export_result(base_model, cfg, Path(__file__).resolve().parents[2])
        restored_model = restore_model_from_blob(export_result.blob, cfg, ctx.device)
        final_val_loss, final_val_bpb = eval_validation(
            cfg,
            restored_model,
            ctx,
            grad_accum_steps,
            val_tokens,
            base_bytes_lut,
            has_leading_space_lut,
            is_boundary_token_lut,
        )
        completed_within_cap = training_time_ms / 1000.0 <= cfg.training.max_wallclock_seconds if cfg.training.max_wallclock_seconds > 0 else True
        decision = make_promotion_decision(cfg, export_result.total_bytes, completed_within_cap, final_val_bpb)

        summary = {
            "run_id": cfg.training.run_id,
            "ablation": cfg.ablation,
            "model_params": count_parameters(base_model),
            "training_time_ms": training_time_ms,
            "bytes_model": export_result.model_bytes,
            "bytes_code": export_result.code_bytes,
            "bytes_total": export_result.total_bytes,
            "pre_export_val_loss": last_val_loss,
            "pre_export_val_bpb": last_val_bpb,
            "final_val_loss": final_val_loss,
            "final_val_bpb": final_val_bpb,
            "within_budget": decision.within_budget,
            "completed_within_cap": decision.completed_within_cap,
            "beats_recurrent_baseline": decision.beats_recurrent_baseline,
        }
        if ctx.master:
            write_json(artifacts.summary_path, summary)
            log0(f"export_mode:{export_result.mode} bytes_total:{export_result.total_bytes}")
            log0(f"final_roundtrip val_loss:{final_val_loss:.8f} val_bpb:{final_val_bpb:.8f}")
            if cfg.export.write_submission_package and decision.approved:
                track_dir = (
                    cfg.export.submission_track
                    if cfg.export.submission_track.startswith("track_")
                    else f"track_{cfg.export.submission_track}"
                )
                package_dir = Path("records") / track_dir / cfg.training.run_id
                write_submission_package(
                    package_dir=package_dir,
                    package_root=Path(__file__).resolve().parents[2],
                    train_log_path=artifacts.log_path,
                    summary_path=artifacts.summary_path,
                )
                log0(f"submission_package:{package_dir}")

    finally:
        cleanup_distributed(ctx)
