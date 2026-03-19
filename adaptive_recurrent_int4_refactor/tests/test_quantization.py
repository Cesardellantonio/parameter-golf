import torch

from adaptive_recurrent_int4.config import ExperimentConfig
from adaptive_recurrent_int4.export import count_package_code_bytes, write_submission_package
from adaptive_recurrent_int4.quantization import (
    dequantize_state_dict_int4,
    pack_int4,
    quantize_state_dict_int4,
    unpack_int4,
)
from pathlib import Path


def test_pack_unpack_roundtrip():
    q = torch.tensor([-7, -3, 0, 2, 7, 1, -1], dtype=torch.int8)
    packed = pack_int4(q)
    restored = unpack_int4(packed, q.numel())
    assert torch.equal(q, restored)


def test_state_dict_int4_roundtrip_shapes_and_dtypes():
    cfg = ExperimentConfig.from_env()
    state = {
        "linear.weight": torch.randn(32, 16, dtype=torch.float32),
        "small.bias": torch.randn(8, dtype=torch.float32),
    }
    obj = quantize_state_dict_int4(state, cfg)
    restored = dequantize_state_dict_int4(obj)
    assert restored["linear.weight"].shape == state["linear.weight"].shape
    assert restored["linear.weight"].dtype == state["linear.weight"].dtype
    assert restored["small.bias"].shape == state["small.bias"].shape


def test_write_submission_package_copies_runnable_layout(tmp_path: Path):
    package_root = tmp_path / "pkg"
    (package_root / "src" / "adaptive_recurrent_int4").mkdir(parents=True)
    (package_root / "configs").mkdir(parents=True)
    (package_root / "run_training.py").write_text("print('run')\n", encoding="utf-8")
    (package_root / "pyproject.toml").write_text("[project]\nname='x'\n", encoding="utf-8")
    (package_root / "README.md").write_text("# package\n", encoding="utf-8")
    (package_root / "src" / "adaptive_recurrent_int4" / "__init__.py").write_text("", encoding="utf-8")
    (package_root / "configs" / "recurrent.env").write_text("ABLATION=recurrent\n", encoding="utf-8")
    train_log = tmp_path / "train.log"
    train_log.write_text("log\n", encoding="utf-8")
    summary = tmp_path / "summary.json"
    summary.write_text('{"run_id":"x"}\n', encoding="utf-8")

    package_dir = write_submission_package(
        package_dir=tmp_path / "records" / "track_non_record_16mb" / "x",
        package_root=package_root,
        train_log_path=train_log,
        summary_path=summary,
    )

    assert (package_dir / "run_training.py").is_file()
    assert (package_dir / "pyproject.toml").is_file()
    assert (package_dir / "README.md").is_file()
    assert (package_dir / "submission.json").is_file()
    assert (package_dir / "train.log").is_file()
    assert (package_dir / "src" / "adaptive_recurrent_int4" / "__init__.py").is_file()
    assert (package_dir / "configs" / "recurrent.env").is_file()


def test_count_package_code_bytes_sums_entrypoint_and_src(tmp_path: Path):
    package_root = tmp_path / "pkg"
    (package_root / "src" / "adaptive_recurrent_int4").mkdir(parents=True)
    (package_root / "run_training.py").write_text("print('run')\n", encoding="utf-8")
    module = package_root / "src" / "adaptive_recurrent_int4" / "__init__.py"
    module.write_text("__all__ = []\n", encoding="utf-8")

    expected = len((package_root / "run_training.py").read_bytes()) + len(module.read_bytes())

    assert count_package_code_bytes(package_root) == expected
