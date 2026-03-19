# Adaptive Recurrent Int4 Handoff Report

Date authored: 2026-03-19

Repo state for this report:

- Repo root: `parameter-golf`
- Branch: `codex/runpod-adaptive-recurrent-int4`
- Commit: `8269d61` (`Fix empty-cache validation shape`)
- Diff basis: `origin/main..HEAD`

## Status Summary

The modified CUDA trainer now runs end-to-end on Runpod and produces reproducible summary JSON artifacts for smoke and ablation runs. The smoke path completed successfully. The cache-disabled recurrent baseline reached the best score observed in this branch, but its exported artifact exceeded the `16,000,000` byte budget. Two budget-compliant int4 candidates (`recurrent_int4_qat_cache` and `recurrent_kv2_fallback`) both completed within the 600-second wallclock cap and stayed well under the artifact limit, but both underperformed the recurrent baseline after exact roundtrip reload and therefore did not produce a submission package.

## Implementation Snapshot

### Branch-Level Change Summary

Relative to `origin/main`, this branch changes 6 tracked files with `1583` insertions and `883` deletions.

Changed files and introduced behavior:

| File | Change introduced |
| --- | --- |
| `train_gpt.py` | Reworked from the stock CUDA trainer into an adaptive recurrent/int4 experiment harness with ablation presets, artifact-budget enforcement, roundtrip validation, candidate gating, and submission package generation. |
| `README.md` | Added public-facing documentation for the adaptive experiment harness and the Runpod workflow. |
| `docs/runpod_modified_trainer.md` | Added step-by-step Runpod bootstrap and experiment execution notes for the modified branch. |
| `scripts/prepare_runpod_fork.sh` | Added a helper to create or attach a GitHub fork, switch/create the branch, and push it. |
| `scripts/runpod_train.sh` | Added a single entrypoint for `smoke`, `baseline`, `candidate`, and `scale8` Runpod runs. |
| `tests/test_train_gpt_helpers.py` | Added helper tests covering int4 packing, cache fallback behavior, quantized-state roundtrip, and submission-package generation. |

### Empty-Cache Validation Fix

Commit `8269d61` changed `ContinuousCache.mix()` so that the empty-cache path reshapes logits to 2D before applying `log_softmax`. This prevents a shape mismatch during validation when `cache.keys` is empty at the start of evaluation. The fix is small but operationally important because the first remote smoke run hit this path and failed before the fix landed.

### Helper-Test Coverage Added In Branch

`tests/test_train_gpt_helpers.py` covers:

- `pack_int4()` and `unpack_int4()` roundtrip correctness
- `ContinuousCache.mix()` equivalence to base `log_softmax` when `CACHE_LAMBDA=0`
- int4 quantize/dequantize state-dict roundtrip shape and dtype preservation
- `write_submission_package()` output creation for `train_gpt.py`, `train.log`, `README.md`, and `submission.json`

## Trainer Interface And Behavior

### Experiment Control Surface

The branch introduces or operationalizes the following control-plane environment variables:

| Variable | Meaning |
| --- | --- |
| `RUN_MODE` | Chooses preset behavior for `smoke`, `ablation`, or `full`. |
| `ABLATION` | Chooses model/export preset. Used values in completed runs were `recurrent`, `recurrent_int4_qat_cache`, and `recurrent_kv2_fallback`. |
| `WRITE_SUBMISSION_PACKAGE` | Enables candidate packaging when gating conditions pass. |
| `SUBMISSION_TRACK` | Submission target folder. Completed remote runs used `non_record_16mb`. |
| `ARTIFACT_BUDGET_BYTES` | Byte cap used for gate enforcement; completed remote runs used `16000000`. |
| `PROMOTION_BASELINE_SUMMARY_PATH` | Path to the recurrent baseline summary JSON used for candidate comparison. Required when `WRITE_SUBMISSION_PACKAGE=1`. |
| `DATA_PATH` | Dataset root. Remote runs used `./data/datasets/fineweb10B_sp1024`. |
| `TOKENIZER_PATH` | Tokenizer model path. Remote runs used `./data/tokenizers/fineweb_1024_bpe.model`. |
| `RUN_ID` | Explicit run identifier used for log and summary file naming. |

### Run-Mode Presets Used

`RUN_MODE=smoke` default preset:

- `ITERATIONS=8`
- `WARMUP_STEPS=0`
- `WARMDOWN_ITERS=0`
- `TRAIN_BATCH_TOKENS=8192`
- `VAL_BATCH_SIZE=8192`
- `VAL_LOSS_EVERY=0`
- `TRAIN_LOG_EVERY=1`
- `MAX_WALLCLOCK_SECONDS=0`

Actual smoke run override:

- `VAL_BATCH_SIZE=65536`

`RUN_MODE=ablation` default preset:

- `ITERATIONS=2000`
- `WARMUP_STEPS=20`
- `VAL_LOSS_EVERY=200`
- `TRAIN_LOG_EVERY=50`
- `MAX_WALLCLOCK_SECONDS=600` inherited from the trainer default

### Ablation Meanings Used In Completed Remote Runs

| Ablation | Behavior |
| --- | --- |
| `recurrent` | Recurrent architecture enabled, cache eval disabled, QAT disabled, export mode `raw`. |
| `recurrent_int4_qat_cache` | Recurrent architecture enabled, cache eval enabled, QAT enabled, export mode `int4`. |
| `recurrent_kv2_fallback` | Same as `recurrent_int4_qat_cache`, but overrides `NUM_KV_HEADS=2` instead of the default `1`. |

### Packaging Gate

Candidate package generation is gated by three conditions:

1. `bytes_total <= ARTIFACT_BUDGET_BYTES`
2. training completed within `MAX_WALLCLOCK_SECONDS`
3. exact roundtrip `final_val_bpb` beats the recurrent baseline loaded from `PROMOTION_BASELINE_SUMMARY_PATH`

If any of the three conditions fail, the script writes the summary JSON but skips package creation.

## Architecture And Default Config Used In Remote Runs

### Model Family

The remote runs in this branch used the adaptive recurrent decoder path rather than the stock baseline path. The implemented model family includes:

- shared recurrent decoder blocks with cheap per-depth reuse
- eval-time continuous cache mixing in validation/evaluation only
- optional fake-int4 quantization-aware training near the end of training
- packed int4 export for compressed artifacts
- exact roundtrip evaluation by exporting, restoring into a fresh model, and re-running validation

### Default Recurrent Shape Used

Unless overridden by the ablation preset, the recurrent runs used:

- `VOCAB_SIZE=1024`
- `MODEL_DIM=768`
- `NUM_HEADS=12`
- `NUM_KV_HEADS=1`
- `UNIQUE_BLOCKS=4`
- `REPEAT_FACTOR=3`
- `effective_layers=12`
- `MLP_MULT=2`
- `TIE_EMBEDDINGS=1`
- `TRAIN_SEQ_LEN=1024`

### Eval-Time Cache Parameters Used

- `CACHE_WINDOW=1024`
- `CACHE_THETA=25.0`
- `CACHE_LAMBDA=0.12`

### Compression-Aware Parameters Used

- `QAT_START_FRAC=0.8`
- `SPARSITY_LAMBDA=1e-6`
- `FAKE_INT4_CLIP_PERCENTILE=99.9`
- `INT4_KEEP_FP16_MAX_NUMEL=65536`
- `INT4_CLIP_PERCENTILE=99.9`

### Optimization Parameters Used

- `MATRIX_LR=0.03`
- `SCALAR_LR=0.002`
- `EMBED_LR=0.04`
- `BETA1=0.9`
- `BETA2=0.95`
- `ADAM_EPS=1e-8`
- `MUON_MOMENTUM=0.95`
- `MUON_BACKEND_STEPS=5`
- `GRAD_CLIP_NORM=1.0`

## Experiment Environment

Reproducibility-relevant environment facts:

- Remote provider: Runpod
- Remote GPU shape: `1xH100 SXM`
- Remote workspace: `/workspace/parameter-golf`
- Code branch on pod: `codex/runpod-adaptive-recurrent-int4`
- Commit on pod: `8269d61`
- Dataset/tokenizer variant: `sp1024`
- Smoke bootstrap download used: `python3 data/cached_challenge_fineweb.py --variant sp1024 --train-shards 1`
- Ablation runs used the full validation pipeline and a `600` second wallclock cap
- All completed runs were executed with `torchrun --standalone --nproc_per_node=1`

## Run Results

Lower `val_bpb` is better. `pre_export_*` metrics are measured before artifact export. `final_*` metrics are measured after exact roundtrip reload of the exported artifact into a fresh model.

| run_id | ablation | model_params | training_time_ms | bytes_model | bytes_code | bytes_total | pre_export_val_loss | pre_export_val_bpb | final_val_loss | final_val_bpb | within_budget | completed_within_cap | beats_recurrent_baseline |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- | --- |
| `smoke_fast_20260319T173257Z` | `recurrent_int4_qat_cache` | 15377088 | 2882.688 | 7175968 | 62093 | 7238061 | 5.66216316 | 3.35345196 | 5.66365098 | 3.35433313 | `true` | `true` | `true` |
| `baseline_20260319T174035Z` | `recurrent` | 15377088 | 599574.916 | 24533756 | 62093 | 24595849 | 2.59113048 | 1.53461342 | 2.59105996 | 1.53457166 | `false` | `true` | `true` |
| `candidate_20260319T175451Z` | `recurrent_int4_qat_cache` | 15377088 | 599734.500 | 6807436 | 62093 | 6869529 | 2.66351117 | 1.57748134 | 2.96760736 | 1.75758424 | `true` | `true` | `false` |
| `candidate_20260319T180925Z` | `recurrent_kv2_fallback` | 15770304 | 599196.482 | 6521258 | 62093 | 6583351 | 2.63840553 | 1.56261237 | 2.94838650 | 1.74620056 | `true` | `true` | `false` |

### Roundtrip Delta Summary

`final_val_bpb - pre_export_val_bpb`:

- `smoke_fast_20260319T173257Z`: `+0.00088117`
- `baseline_20260319T174035Z`: `-0.00004177`
- `candidate_20260319T175451Z`: `+0.18010289`
- `candidate_20260319T180925Z`: `+0.18358819`

## Findings

### Factual Findings

- The smoke path is operational on Runpod and produced both a train log and summary JSON.
- The best score observed in this branch was the raw recurrent baseline: `final_val_bpb=1.53457166`.
- The raw recurrent baseline is not artifact-eligible because `bytes_total=24595849`, which is above the `16000000` byte cap.
- Both int4 candidates were artifact-eligible and wallclock-eligible:
  - `recurrent_int4_qat_cache`: `bytes_total=6869529`
  - `recurrent_kv2_fallback`: `bytes_total=6583351`
- Neither int4 candidate beat the recurrent baseline after exact roundtrip reload:
  - `recurrent_int4_qat_cache`: `1.75758424`
  - `recurrent_kv2_fallback`: `1.74620056`
  - recurrent baseline reference: `1.53457166`
- Because `beats_recurrent_baseline=false` for both candidate runs, package creation was skipped in both cases.
- The `recurrent_kv2_fallback` candidate was better than the `recurrent_int4_qat_cache` candidate after exact roundtrip reload (`1.74620056` vs `1.75758424`), while also using fewer total artifact bytes (`6583351` vs `6869529`).

### Direct Interpretation From Observed Metrics

- The largest observed regression occurs between `pre_export_val_bpb` and `final_val_bpb` for the two artifact-eligible int4 runs.
- The recurrent baseline shows essentially no roundtrip degradation, while the int4 candidates show roughly `+0.18` `val_bpb` degradation after export/reload.
- Based strictly on the observed metrics, export/roundtrip degradation is the primary current bottleneck rather than basic training instability.

## Leaderboard Comparison

Lower `val_bpb` is better.

### Best Scores From This Branch

- Best raw run, not artifact-eligible: `1.53457166` (`baseline_20260319T174035Z`)
- Best budget-compliant run: `1.74620056` (`candidate_20260319T180925Z`)

### Current Public Repo README During Report Authoring

Observed on 2026-03-19 from the public `openai/parameter-golf` README:

- Record leaderboard entry shown: `Naive Baseline = 1.2244`
- Notable non-record run shown: `4-Hour Baseline = 1.2074`

Comparison against public repo README values:

| Reference | Score | Delta vs best raw run (`1.53457166`) | Delta vs best budget-compliant run (`1.74620056`) |
| --- | ---: | ---: | ---: |
| Public record baseline | 1.2244 | +0.3102 worse | +0.5218 worse |
| Public notable non-record baseline | 1.2074 | +0.3272 worse | +0.5388 worse |

### User-Supplied Leaderboard Screenshot

The user-provided screenshot listed:

- `2048 seq length = 1.2060`
- `fp16 Embed = 1.2197`
- `Naive Baseline = 1.2244`

Comparison against the screenshot values:

| Reference | Score | Delta vs best raw run (`1.53457166`) | Delta vs best budget-compliant run (`1.74620056`) |
| --- | ---: | ---: | ---: |
| Screenshot #1 (`2048 seq length`) | 1.2060 | +0.3286 worse | +0.5402 worse |
| Screenshot #2 (`fp16 Embed`) | 1.2197 | +0.3149 worse | +0.5265 worse |
| Screenshot #3 (`Naive Baseline`) | 1.2244 | +0.3102 worse | +0.5218 worse |

Note: the screenshot and the public README do not show the same set of rows. This report treats the public repo README and the screenshot as separate reference snapshots.

## Artifact And Path Appendix

### Local Modified Files

Repo root:

- `/Users/cesar.dellantonio/Dropbox (Personal)/Claude/python_course/Ai Model/parameter-golf`

Modified or added files in this branch:

- `train_gpt.py`
- `README.md`
- `docs/runpod_modified_trainer.md`
- `scripts/prepare_runpod_fork.sh`
- `scripts/runpod_train.sh`
- `tests/test_train_gpt_helpers.py`

### Remote Summary JSON Paths

- `/workspace/parameter-golf/logs/smoke_fast_20260319t173257z.summary.json`
- `/workspace/parameter-golf/logs/baseline_20260319t174035z.summary.json`
- `/workspace/parameter-golf/logs/candidate_20260319t175451z.summary.json`
- `/workspace/parameter-golf/logs/candidate_20260319t180925z.summary.json`

### Remote Train Log Paths

- `/workspace/parameter-golf/logs/smoke_fast_20260319t173257z.train.log`
- `/workspace/parameter-golf/logs/baseline_20260319t174035z.train.log`
- `/workspace/parameter-golf/logs/candidate_20260319t175451z.train.log`
- `/workspace/parameter-golf/logs/candidate_20260319t180925z.train.log`

Additional preliminary smoke log files present on the pod:

- `/workspace/parameter-golf/logs/smoke_20260319t172951z.train.log`
- `/workspace/parameter-golf/logs/smoke_20260319t173028z.train.log`

### Remote Repro Commands Used

Smoke run:

```bash
ABLATION=recurrent_int4_qat_cache \
ARTIFACT_BUDGET_BYTES=16000000 \
DATA_PATH=./data/datasets/fineweb10B_sp1024 \
RUN_ID=smoke_fast_20260319T173257Z \
RUN_MODE=smoke \
SUBMISSION_TRACK=non_record_16mb \
TOKENIZER_PATH=./data/tokenizers/fineweb_1024_bpe.model \
VAL_BATCH_SIZE=65536 \
WRITE_SUBMISSION_PACKAGE=0 \
torchrun --standalone --nproc_per_node=1 train_gpt.py
```

Recurrent baseline:

```bash
ABLATION=recurrent \
ARTIFACT_BUDGET_BYTES=16000000 \
DATA_PATH=./data/datasets/fineweb10B_sp1024 \
RUN_ID=baseline_20260319T174035Z \
RUN_MODE=ablation \
SUBMISSION_TRACK=non_record_16mb \
TOKENIZER_PATH=./data/tokenizers/fineweb_1024_bpe.model \
WRITE_SUBMISSION_PACKAGE=0 \
torchrun --standalone --nproc_per_node=1 train_gpt.py
```

Int4 cache candidate:

```bash
ABLATION=recurrent_int4_qat_cache \
ARTIFACT_BUDGET_BYTES=16000000 \
DATA_PATH=./data/datasets/fineweb10B_sp1024 \
PROMOTION_BASELINE_SUMMARY_PATH=/workspace/parameter-golf/logs/baseline_20260319t174035z.summary.json \
RUN_ID=candidate_20260319T175451Z \
RUN_MODE=ablation \
SUBMISSION_TRACK=non_record_16mb \
TOKENIZER_PATH=./data/tokenizers/fineweb_1024_bpe.model \
WRITE_SUBMISSION_PACKAGE=1 \
torchrun --standalone --nproc_per_node=1 train_gpt.py
```

KV2 fallback candidate:

```bash
ABLATION=recurrent_kv2_fallback \
ARTIFACT_BUDGET_BYTES=16000000 \
DATA_PATH=./data/datasets/fineweb10B_sp1024 \
PROMOTION_BASELINE_SUMMARY_PATH=/workspace/parameter-golf/logs/baseline_20260319t174035z.summary.json \
RUN_ID=candidate_20260319T180925Z \
RUN_MODE=ablation \
SUBMISSION_TRACK=non_record_16mb \
TOKENIZER_PATH=./data/tokenizers/fineweb_1024_bpe.model \
WRITE_SUBMISSION_PACKAGE=1 \
torchrun --standalone --nproc_per_node=1 train_gpt.py
```

### Submission Package Status

No new folder was produced under `records/track_non_record_16mb/` from the completed candidate runs in this branch. The only non-record folder visible on the pod after these runs was the upstream sample record already present in the repository.
