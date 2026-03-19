# Adaptive Recurrent Int4 — Refactored Implementation Package

This package refactors the single-file `train_gpt_adaptive_recurrent_int4.py` prototype into a modular codebase that an implementation team can extend safely.

## What this refactor preserves

- shared recurrent decoder blocks with cheap per-depth adapters
- grouped / multi-query style attention via `num_kv_heads`
- evaluation-time continuous cache mixing
- late-stage fake-int4 quantization-aware forward pass
- row-wise int4 packing and exact roundtrip reload utilities
- tokenizer-aware validation using bits-per-byte
- distributed-friendly training entrypoint layout

## File layout

```text
adaptive_recurrent_int4_refactor/
├── README.md
├── docs/
│   └── implementation_handoff.md
├── configs/
│   ├── recurrent.env
│   ├── recurrent_int4_qat_cache.env
│   └── recurrent_kv2_fallback.env
├── run_training.py
├── pyproject.toml
├── src/
│   └── adaptive_recurrent_int4/
│       ├── __init__.py
│       ├── cache.py
│       ├── config.py
│       ├── data.py
│       ├── distributed.py
│       ├── evaluation.py
│       ├── export.py
│       ├── layers.py
│       ├── model.py
│       ├── optim.py
│       ├── quantization.py
│       ├── runner.py
│       ├── tokenizer_eval.py
│       └── utils.py
└── tests/
    ├── test_cache.py
    ├── test_model_shapes.py
    └── test_quantization.py
```

## Recommended team workflow

1. Keep the **architecture** in `model.py` stable.
2. Keep the **export path** isolated inside `quantization.py` and `export.py`.
3. Keep **evaluation semantics** stable in `evaluation.py`.
4. Treat `runner.py` as orchestration only.
5. Add future int8 / mixed-precision export work behind the exporter interface rather than touching the model.

## Quick smoke checks

```bash
cd adaptive_recurrent_int4_refactor
python -m pytest -q
python run_training.py --print-config
```

## Important note

This refactor is designed as a clean implementation handoff based on the provided prototype and run-report behavior. It is intentionally readable and modular. It is not claiming to reproduce the exact internal Runpod branch byte-for-byte without merging any branch-only logic that was not present in the supplied prototype file.
