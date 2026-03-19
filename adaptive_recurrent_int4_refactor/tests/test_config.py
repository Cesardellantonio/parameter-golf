from adaptive_recurrent_int4.config import ExperimentConfig


def test_smoke_presets_respect_explicit_env_overrides(monkeypatch):
    monkeypatch.setenv("RUN_MODE", "smoke")
    monkeypatch.setenv("VAL_BATCH_SIZE", "65536")

    cfg = ExperimentConfig.from_env()

    assert cfg.training.iterations == 8
    assert cfg.training.val_batch_size == 65536
    assert cfg.training.max_wallclock_seconds == 0.0


def test_kv2_fallback_only_changes_num_kv_heads_when_not_explicitly_overridden(monkeypatch):
    monkeypatch.setenv("ABLATION", "recurrent_kv2_fallback")
    monkeypatch.setenv("NUM_KV_HEADS", "4")

    cfg = ExperimentConfig.from_env()

    assert cfg.model.num_kv_heads == 4


def test_ptq_ablation_disables_cache_and_qat(monkeypatch):
    monkeypatch.setenv("ABLATION", "recurrent_int4_ptq")
    monkeypatch.delenv("ENABLE_CACHE_EVAL", raising=False)
    monkeypatch.delenv("ENABLE_QAT", raising=False)
    monkeypatch.delenv("EXPORT_MODE", raising=False)

    cfg = ExperimentConfig.from_env()

    assert cfg.cache.enable_cache_eval is False
    assert cfg.quantization.enable_qat is False
    assert cfg.export.export_mode == "int4"
