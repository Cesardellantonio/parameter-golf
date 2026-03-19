from __future__ import annotations

import importlib.util
import tempfile
import unittest
from pathlib import Path


TORCH_AVAILABLE = importlib.util.find_spec("torch") is not None

if TORCH_AVAILABLE:
    import torch
    import train_gpt
else:
    torch = None
    train_gpt = None


@unittest.skipUnless(TORCH_AVAILABLE, "torch is required for train_gpt helper tests")
class TrainGptHelperTests(unittest.TestCase):
    def test_pack_unpack_roundtrip(self) -> None:
        q = torch.tensor([-7, -3, 0, 2, 7], dtype=torch.int8)
        packed = train_gpt.pack_int4(q)
        restored = train_gpt.unpack_int4(packed, q.numel())
        self.assertTrue(torch.equal(restored, q))

    def test_cache_lambda_zero_matches_base_log_softmax(self) -> None:
        cache = train_gpt.ContinuousCache(window=8, theta=1.0, lam=0.0, vocab_size=5, device=torch.device("cpu"))
        logits = torch.randn(2, 3, 5)
        hidden = torch.randn(2, 3, 4)
        mixed = cache.mix(logits, hidden)
        expected = torch.nn.functional.log_softmax(logits, dim=-1)
        self.assertTrue(torch.allclose(mixed, expected, atol=1e-6))

    def test_quantized_state_roundtrip(self) -> None:
        cfg = train_gpt.H(run_mode="smoke", ablation="recurrent_int4_qat_cache")
        state = {
            "linear.weight": torch.randn(4, 6, dtype=torch.float32),
            "adapter.bias": torch.randn(6, dtype=torch.float32),
        }
        obj = train_gpt.quantize_state_dict_int4(state, cfg)
        restored = train_gpt.dequantize_state_dict_int4(obj)
        self.assertEqual(restored["linear.weight"].shape, state["linear.weight"].shape)
        self.assertEqual(restored["linear.weight"].dtype, state["linear.weight"].dtype)
        self.assertEqual(restored["adapter.bias"].shape, state["adapter.bias"].shape)

    def test_write_submission_package(self) -> None:
        cfg = train_gpt.H(
            run_mode="smoke",
            ablation="recurrent_int4_qat_cache",
            write_submission_package=True,
            promotion_baseline_summary_path="/tmp/baseline.json",
        )
        cfg.author = "Tester"
        cfg.github_id = "tester"
        summary = {
            "name": "test_run",
            "ablation": cfg.ablation,
            "architecture": "recurrent",
            "artifact_kind": "int4_zlib",
            "pre_export_val_loss": 2.0,
            "pre_export_val_bpb": 1.2,
            "final_val_loss": 2.1,
            "final_val_bpb": 1.21,
            "bytes_model": 123,
            "bytes_code": 456,
            "bytes_total": 579,
            "training_time_ms": 1000,
            "world_size": 1,
            "peak_memory_allocated_mib": None,
            "peak_memory_reserved_mib": None,
            "artifact_budget_bytes": cfg.artifact_budget_bytes,
            "run_id": cfg.run_id,
        }

        with tempfile.TemporaryDirectory() as tmpdir:
            repo_root = Path(tmpdir)
            (repo_root / "records" / "track_non_record_16mb").mkdir(parents=True)
            (repo_root / "train_gpt.py").write_text("# snapshot\n", encoding="utf-8")
            log_path = repo_root / "train.log"
            log_path.write_text("train log\n", encoding="utf-8")

            package_dir = train_gpt.write_submission_package(repo_root, cfg, summary, log_path)

            self.assertTrue((package_dir / "train_gpt.py").is_file())
            self.assertTrue((package_dir / "train.log").is_file())
            self.assertTrue((package_dir / "README.md").is_file())
            self.assertTrue((package_dir / "submission.json").is_file())


if __name__ == "__main__":
    unittest.main()
