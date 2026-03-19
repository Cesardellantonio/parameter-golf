from __future__ import annotations

import dataclasses
import os
import uuid


def env_present(name: str) -> bool:
    return name in os.environ


def env_bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    raw = raw.strip().lower()
    if raw in {"1", "true", "yes", "y", "on"}:
        return True
    if raw in {"0", "false", "no", "n", "off"}:
        return False
    raise ValueError(f"{name} must be boolean-like, got {raw!r}")


def maybe_set(obj: object, attr: str, value: object, env_name: str) -> None:
    if not env_present(env_name):
        setattr(obj, attr, value)


@dataclasses.dataclass
class DataConfig:
    data_path: str = "./data/datasets/fineweb10B_sp1024"
    tokenizer_path: str = "./data/tokenizers/fineweb_1024_bpe.model"
    train_files: str = dataclasses.field(init=False)
    val_files: str = dataclasses.field(init=False)

    @classmethod
    def from_env(cls) -> "DataConfig":
        return cls(
            data_path=os.environ.get("DATA_PATH", "./data/datasets/fineweb10B_sp1024"),
            tokenizer_path=os.environ.get("TOKENIZER_PATH", "./data/tokenizers/fineweb_1024_bpe.model"),
        )

    def __post_init__(self) -> None:
        self.train_files = os.path.join(self.data_path, "fineweb_train_*.bin")
        self.val_files = os.path.join(self.data_path, "fineweb_val_*.bin")


@dataclasses.dataclass
class TrainingConfig:
    run_id: str = dataclasses.field(default_factory=lambda: str(uuid.uuid4()))
    seed: int = 1337
    iterations: int = 12000
    warmup_steps: int = 64
    warmdown_iters: int = 1200
    train_batch_tokens: int = 524288
    train_seq_len: int = 1024
    val_batch_size: int = 524288
    val_loss_every: int = 500
    train_log_every: int = 100
    max_wallclock_seconds: float = 600.0

    @classmethod
    def from_env(cls) -> "TrainingConfig":
        return cls(
            run_id=os.environ.get("RUN_ID", str(uuid.uuid4())),
            seed=int(os.environ.get("SEED", 1337)),
            iterations=int(os.environ.get("ITERATIONS", 12000)),
            warmup_steps=int(os.environ.get("WARMUP_STEPS", 64)),
            warmdown_iters=int(os.environ.get("WARMDOWN_ITERS", 1200)),
            train_batch_tokens=int(os.environ.get("TRAIN_BATCH_TOKENS", 524288)),
            train_seq_len=int(os.environ.get("TRAIN_SEQ_LEN", 1024)),
            val_batch_size=int(os.environ.get("VAL_BATCH_SIZE", 524288)),
            val_loss_every=int(os.environ.get("VAL_LOSS_EVERY", 500)),
            train_log_every=int(os.environ.get("TRAIN_LOG_EVERY", 100)),
            max_wallclock_seconds=float(os.environ.get("MAX_WALLCLOCK_SECONDS", 600.0)),
        )


@dataclasses.dataclass
class ModelConfig:
    vocab_size: int = 1024
    model_dim: int = 768
    num_heads: int = 12
    num_kv_heads: int = 1
    unique_blocks: int = 4
    repeat_factor: int = 3
    mlp_mult: int = 2
    tie_embeddings: bool = True
    rope_base: float = 10000.0
    logit_softcap: float = 30.0
    qk_gain_init: float = 1.25

    @classmethod
    def from_env(cls) -> "ModelConfig":
        return cls(
            vocab_size=int(os.environ.get("VOCAB_SIZE", 1024)),
            model_dim=int(os.environ.get("MODEL_DIM", 768)),
            num_heads=int(os.environ.get("NUM_HEADS", 12)),
            num_kv_heads=int(os.environ.get("NUM_KV_HEADS", 1)),
            unique_blocks=int(os.environ.get("UNIQUE_BLOCKS", 4)),
            repeat_factor=int(os.environ.get("REPEAT_FACTOR", 3)),
            mlp_mult=int(os.environ.get("MLP_MULT", 2)),
            tie_embeddings=env_bool("TIE_EMBEDDINGS", True),
            rope_base=float(os.environ.get("ROPE_BASE", 10000.0)),
            logit_softcap=float(os.environ.get("LOGIT_SOFTCAP", 30.0)),
            qk_gain_init=float(os.environ.get("QK_GAIN_INIT", 1.25)),
        )

    @property
    def num_layers(self) -> int:
        return self.unique_blocks * self.repeat_factor


@dataclasses.dataclass
class CacheConfig:
    cache_window: int = 1024
    cache_theta: float = 25.0
    cache_lambda: float = 0.12
    enable_cache_eval: bool = True

    @classmethod
    def from_env(cls) -> "CacheConfig":
        return cls(
            cache_window=int(os.environ.get("CACHE_WINDOW", 1024)),
            cache_theta=float(os.environ.get("CACHE_THETA", 25.0)),
            cache_lambda=float(os.environ.get("CACHE_LAMBDA", 0.12)),
            enable_cache_eval=env_bool("ENABLE_CACHE_EVAL", True),
        )


@dataclasses.dataclass
class OptimizationConfig:
    matrix_lr: float = 0.03
    scalar_lr: float = 0.002
    embed_lr: float = 0.04
    beta1: float = 0.9
    beta2: float = 0.95
    adam_eps: float = 1e-8
    muon_momentum: float = 0.95
    muon_backend_steps: int = 5
    grad_clip: float = 1.0

    @classmethod
    def from_env(cls) -> "OptimizationConfig":
        return cls(
            matrix_lr=float(os.environ.get("MATRIX_LR", 0.03)),
            scalar_lr=float(os.environ.get("SCALAR_LR", 0.002)),
            embed_lr=float(os.environ.get("EMBED_LR", 0.04)),
            beta1=float(os.environ.get("BETA1", 0.9)),
            beta2=float(os.environ.get("BETA2", 0.95)),
            adam_eps=float(os.environ.get("ADAM_EPS", 1e-8)),
            muon_momentum=float(os.environ.get("MUON_MOMENTUM", 0.95)),
            muon_backend_steps=int(os.environ.get("MUON_BACKEND_STEPS", 5)),
            grad_clip=float(os.environ.get("GRAD_CLIP_NORM", os.environ.get("GRAD_CLIP", 1.0))),
        )


@dataclasses.dataclass
class QuantizationConfig:
    qat_start_frac: float = 0.8
    sparsity_lambda: float = 1e-6
    fake_int4_clip_percentile: float = 99.9
    int4_keep_fp16_max_numel: int = 65536
    int4_clip_percentile: float = 99.9
    enable_qat: bool = False

    @classmethod
    def from_env(cls) -> "QuantizationConfig":
        return cls(
            qat_start_frac=float(os.environ.get("QAT_START_FRAC", 0.8)),
            sparsity_lambda=float(os.environ.get("SPARSITY_LAMBDA", 1e-6)),
            fake_int4_clip_percentile=float(os.environ.get("FAKE_INT4_CLIP_PERCENTILE", 99.9)),
            int4_keep_fp16_max_numel=int(os.environ.get("INT4_KEEP_FP16_MAX_NUMEL", 65536)),
            int4_clip_percentile=float(os.environ.get("INT4_CLIP_PERCENTILE", 99.9)),
            enable_qat=env_bool("ENABLE_QAT", False),
        )


@dataclasses.dataclass
class ExportConfig:
    export_mode: str = "raw"
    artifact_budget_bytes: int = 16_000_000
    write_submission_package: bool = False
    submission_track: str = "non_record_16mb"
    promotion_baseline_summary_path: str | None = None

    @classmethod
    def from_env(cls) -> "ExportConfig":
        return cls(
            export_mode=os.environ.get("EXPORT_MODE", "raw"),
            artifact_budget_bytes=int(os.environ.get("ARTIFACT_BUDGET_BYTES", 16_000_000)),
            write_submission_package=env_bool("WRITE_SUBMISSION_PACKAGE", False),
            submission_track=os.environ.get("SUBMISSION_TRACK", "non_record_16mb"),
            promotion_baseline_summary_path=os.environ.get("PROMOTION_BASELINE_SUMMARY_PATH"),
        )


@dataclasses.dataclass
class ExperimentConfig:
    data: DataConfig = dataclasses.field(default_factory=DataConfig.from_env)
    training: TrainingConfig = dataclasses.field(default_factory=TrainingConfig.from_env)
    model: ModelConfig = dataclasses.field(default_factory=ModelConfig.from_env)
    cache: CacheConfig = dataclasses.field(default_factory=CacheConfig.from_env)
    optimization: OptimizationConfig = dataclasses.field(default_factory=OptimizationConfig.from_env)
    quantization: QuantizationConfig = dataclasses.field(default_factory=QuantizationConfig.from_env)
    export: ExportConfig = dataclasses.field(default_factory=ExportConfig.from_env)
    run_mode: str = dataclasses.field(default_factory=lambda: os.environ.get("RUN_MODE", "full"))
    ablation: str = dataclasses.field(default_factory=lambda: os.environ.get("ABLATION", "recurrent"))

    @classmethod
    def from_env(cls) -> "ExperimentConfig":
        cfg = cls()
        cfg.apply_run_mode_preset()
        cfg.apply_ablation_preset()
        return cfg

    def apply_run_mode_preset(self) -> None:
        if self.run_mode == "smoke":
            maybe_set(self.training, "iterations", 8, "ITERATIONS")
            maybe_set(self.training, "warmup_steps", 0, "WARMUP_STEPS")
            maybe_set(self.training, "warmdown_iters", 0, "WARMDOWN_ITERS")
            maybe_set(self.training, "train_batch_tokens", 8192, "TRAIN_BATCH_TOKENS")
            maybe_set(self.training, "val_batch_size", 8192, "VAL_BATCH_SIZE")
            maybe_set(self.training, "val_loss_every", 0, "VAL_LOSS_EVERY")
            maybe_set(self.training, "train_log_every", 1, "TRAIN_LOG_EVERY")
            maybe_set(self.training, "max_wallclock_seconds", 0.0, "MAX_WALLCLOCK_SECONDS")
        elif self.run_mode == "ablation":
            maybe_set(self.training, "iterations", 2000, "ITERATIONS")
            maybe_set(self.training, "warmup_steps", 20, "WARMUP_STEPS")
            maybe_set(self.training, "val_loss_every", 200, "VAL_LOSS_EVERY")
            maybe_set(self.training, "train_log_every", 50, "TRAIN_LOG_EVERY")

    def apply_ablation_preset(self) -> None:
        if self.ablation == "recurrent":
            maybe_set(self.cache, "enable_cache_eval", False, "ENABLE_CACHE_EVAL")
            maybe_set(self.quantization, "enable_qat", False, "ENABLE_QAT")
            maybe_set(self.export, "export_mode", "raw", "EXPORT_MODE")
        elif self.ablation == "recurrent_cache":
            maybe_set(self.cache, "enable_cache_eval", True, "ENABLE_CACHE_EVAL")
            maybe_set(self.quantization, "enable_qat", False, "ENABLE_QAT")
            maybe_set(self.export, "export_mode", "raw", "EXPORT_MODE")
        elif self.ablation == "recurrent_int4_ptq":
            maybe_set(self.cache, "enable_cache_eval", False, "ENABLE_CACHE_EVAL")
            maybe_set(self.quantization, "enable_qat", False, "ENABLE_QAT")
            maybe_set(self.export, "export_mode", "int4", "EXPORT_MODE")
        elif self.ablation == "recurrent_int4_qat_cache":
            maybe_set(self.cache, "enable_cache_eval", True, "ENABLE_CACHE_EVAL")
            maybe_set(self.quantization, "enable_qat", True, "ENABLE_QAT")
            maybe_set(self.export, "export_mode", "int4", "EXPORT_MODE")
        elif self.ablation == "recurrent_int4_qat":
            maybe_set(self.cache, "enable_cache_eval", False, "ENABLE_CACHE_EVAL")
            maybe_set(self.quantization, "enable_qat", True, "ENABLE_QAT")
            maybe_set(self.export, "export_mode", "int4", "EXPORT_MODE")
        elif self.ablation == "recurrent_kv2_fallback":
            maybe_set(self.cache, "enable_cache_eval", True, "ENABLE_CACHE_EVAL")
            maybe_set(self.quantization, "enable_qat", True, "ENABLE_QAT")
            maybe_set(self.export, "export_mode", "int4", "EXPORT_MODE")
            maybe_set(self.model, "num_kv_heads", 2, "NUM_KV_HEADS")
        elif self.ablation == "recurrent_int8_rowwise":
            maybe_set(self.cache, "enable_cache_eval", False, "ENABLE_CACHE_EVAL")
            maybe_set(self.quantization, "enable_qat", False, "ENABLE_QAT")
            maybe_set(self.export, "export_mode", "int8", "EXPORT_MODE")
        else:
            raise ValueError(f"unknown ablation preset: {self.ablation}")
