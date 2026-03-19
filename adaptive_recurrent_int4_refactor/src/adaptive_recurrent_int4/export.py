from __future__ import annotations

import dataclasses
import io
import json
import shutil
import zlib
from pathlib import Path

import torch

from .config import ExperimentConfig
from .model import RecurrentGPT
from .quantization import (
    dequantize_state_dict_int4,
    deserialize_quantized_state,
    quantize_state_dict_int4,
    serialize_quantized_state,
)


@dataclasses.dataclass
class ExportResult:
    mode: str
    blob: bytes
    model_bytes: int
    code_bytes: int
    total_bytes: int


@dataclasses.dataclass
class PromotionDecision:
    within_budget: bool
    completed_within_cap: bool
    beats_recurrent_baseline: bool

    @property
    def approved(self) -> bool:
        return self.within_budget and self.completed_within_cap and self.beats_recurrent_baseline


def export_state_blob(model: RecurrentGPT, cfg: ExperimentConfig) -> bytes:
    state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    if cfg.export.export_mode == "int4":
        return serialize_quantized_state(quantize_state_dict_int4(state, cfg))
    if cfg.export.export_mode == "raw":
        buf = io.BytesIO()
        torch.save(state, buf)
        return zlib.compress(buf.getvalue(), level=9)
    if cfg.export.export_mode == "int8":
        raise NotImplementedError("int8 export is intentionally left as the next implementation milestone")
    raise ValueError(f"unsupported export mode: {cfg.export.export_mode}")


def restore_model_from_blob(blob: bytes, cfg: ExperimentConfig, device: torch.device) -> RecurrentGPT:
    if cfg.export.export_mode == "int4":
        obj = deserialize_quantized_state(blob)
        state = dequantize_state_dict_int4(obj)
    elif cfg.export.export_mode == "raw":
        state = torch.load(io.BytesIO(zlib.decompress(blob)), map_location="cpu")
    else:
        raise ValueError(f"unsupported export mode: {cfg.export.export_mode}")

    rt_model = RecurrentGPT(cfg).to(device)
    rt_model.load_state_dict(state, strict=True)
    if device.type == "cuda":
        rt_model = rt_model.to(device).bfloat16()
        for name, p in rt_model.named_parameters():
            if p.ndim < 2 or any(k in name for k in ("scale", "mix", "gain", "skip")):
                p.data = p.data.float()
    return rt_model


def count_package_code_bytes(package_root: str | Path) -> int:
    package_root = Path(package_root)
    total = 0
    for rel in ("run_training.py",):
        path = package_root / rel
        if path.is_file():
            total += len(path.read_bytes())
    src_root = package_root / "src"
    if src_root.is_dir():
        for path in sorted(src_root.rglob("*.py")):
            total += len(path.read_bytes())
    return total


def compute_export_result(model: RecurrentGPT, cfg: ExperimentConfig, package_root: str | Path) -> ExportResult:
    blob = export_state_blob(model, cfg)
    code_bytes = count_package_code_bytes(package_root)
    return ExportResult(
        mode=cfg.export.export_mode,
        blob=blob,
        model_bytes=len(blob),
        code_bytes=code_bytes,
        total_bytes=len(blob) + code_bytes,
    )


def load_baseline_bpb(summary_path: str | None) -> float | None:
    if not summary_path:
        return None
    payload = json.loads(Path(summary_path).read_text(encoding="utf-8"))
    return float(payload.get("final_val_bpb"))


def make_promotion_decision(
    cfg: ExperimentConfig,
    total_bytes: int,
    completed_within_cap: bool,
    final_val_bpb: float,
) -> PromotionDecision:
    baseline = load_baseline_bpb(cfg.export.promotion_baseline_summary_path)
    beats_baseline = True if baseline is None else final_val_bpb < baseline
    return PromotionDecision(
        within_budget=total_bytes <= cfg.export.artifact_budget_bytes,
        completed_within_cap=completed_within_cap,
        beats_recurrent_baseline=beats_baseline,
    )


def write_submission_package(
    package_dir: str | Path,
    package_root: str | Path,
    train_log_path: str | Path,
    summary_path: str | Path,
) -> Path:
    package_dir = Path(package_dir)
    package_root = Path(package_root)
    package_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(package_root / "run_training.py", package_dir / "run_training.py")
    if (package_root / "pyproject.toml").is_file():
        shutil.copy2(package_root / "pyproject.toml", package_dir / "pyproject.toml")
    shutil.copy2(train_log_path, package_dir / "train.log")
    shutil.copy2(package_root / "README.md", package_dir / "README.md")
    shutil.copy2(summary_path, package_dir / "submission.json")
    if (package_root / "src").is_dir():
        shutil.copytree(package_root / "src", package_dir / "src", dirs_exist_ok=True)
    if (package_root / "configs").is_dir():
        shutil.copytree(package_root / "configs", package_dir / "configs", dirs_exist_ok=True)
    return package_dir
