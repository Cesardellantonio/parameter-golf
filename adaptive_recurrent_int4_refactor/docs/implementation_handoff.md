# Implementation Handoff

## Goal

Turn the adaptive recurrent/int4 prototype into a maintainable package that separates:

- architecture
- training orchestration
- validation semantics
- quantization/export logic
- candidate packaging and promotion gates

## Why this refactor exists

The original prototype was strong for exploration, but it mixed together:

- data loading
- distributed setup
- model definition
- fake quantization
- evaluation-time cache
- int4 export
- training loop
- roundtrip validation

That makes research iteration fast, but team implementation slow and risky.

## Module responsibilities

### `config.py`
Owns all environment parsing and experiment presets.

### `layers.py`
Pure building blocks: RMSNorm, rotary helpers, attention, MLP, shared block.

### `model.py`
Owns architecture wiring only. No data loading and no file I/O.

### `quantization.py`
Owns fake quantization, int4 packing, row-wise quantization, and dequantization.

### `export.py`
Owns artifact creation, roundtrip restore, budget accounting, promotion gates, and submission-package writing.

### `evaluation.py`
Owns tokenizer-aware validation and continuous-cache evaluation behavior.

### `runner.py`
Owns end-to-end orchestration, logging, JSON summaries, and run lifecycle.

## Extension points for the implementation team

### Highest priority

1. Add `int8_rowwise` export mode.
2. Add mixed precision export policy by tensor name / sensitivity.
3. Add calibration-based tensor sensitivity scoring.
4. Add cache-on vs cache-off roundtrip comparison in summaries.

### Safe changes

- learning rates and schedules
- run presets
- artifact packaging policy
- new exporters
- promotion criteria

### Changes that should stay isolated

- attention math
- recurrent block layout
- tokenizer-aware bpb accounting

## Suggested first engineering tasks

1. Plug in the exact branch summary schema if the branch has additional fields.
2. Add `recurrent_int8_rowwise` as the next ablation.
3. Wire `export_mode` into a strategy registry instead of conditionals.
4. Add a calibration script that scores tensors by loss increase per saved byte.

## Testing expectations

The included tests focus on:

- int4 pack/unpack roundtrip
- empty-cache path correctness
- model forward shape sanity
- exporter roundtrip integrity

Add real end-to-end GPU tests only in your CI or training environment.
