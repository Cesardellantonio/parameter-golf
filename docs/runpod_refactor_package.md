# Runpod Workflow For The Refactored Adaptive Recurrent Int4 Package

This workflow is for the modular package under `adaptive_recurrent_int4_refactor/`.

## Local Prereqs

1. GitHub CLI must be logged in.
2. Your SSH public key should already exist at `~/.ssh/id_ed25519.pub`.
3. Commit the refactor package on its own branch before launching the pod.

## Create The Refactor Branch And Push It

Use the existing fork helper with the refactor branch name:

```bash
cd parameter-golf
./scripts/prepare_runpod_fork.sh codex/runpod-adaptive-recurrent-int4-refactor
```

That helper will:

- create `Cesardellantonio/parameter-golf` if it does not exist,
- add the fork as remote `fork`,
- create or switch to `codex/runpod-adaptive-recurrent-int4-refactor`,
- push the branch to the fork.

## Launch The Pod

Use the official Parameter Golf Runpod template and choose a `1xH100 SXM` pod first.
Enable SSH terminal access and leave the rest of the template at its defaults.

## Bootstrap The Pod

After the pod is ready, SSH in and run:

```bash
cd /workspace
git clone https://github.com/Cesardellantonio/parameter-golf.git
cd parameter-golf
git checkout codex/runpod-adaptive-recurrent-int4-refactor
python3 data/cached_challenge_fineweb.py --variant sp1024 --train-shards 1
./scripts/runpod_refactor_bootstrap.sh
```

The bootstrap helper creates a disposable venv at `/tmp/ari4-venv` with `--system-site-packages` and installs `pytest` into it.

Verify the pod is on the right code:

```bash
git remote -v
git branch --show-current
test -d adaptive_recurrent_int4_refactor
```

## Run Standard Steps

Preflight:

```bash
./scripts/runpod_refactor_train.sh preflight
```

Smoke:

```bash
./scripts/runpod_refactor_train.sh smoke
```

Recurrent baseline reference:

```bash
./scripts/runpod_refactor_train.sh baseline
```

Candidate package run:

```bash
export PROMOTION_BASELINE_SUMMARY_PATH=./adaptive_recurrent_int4_refactor/logs/<baseline-run-id>.summary.json
./scripts/runpod_refactor_train.sh candidate
```

KV2 fallback candidate:

```bash
export PROMOTION_BASELINE_SUMMARY_PATH=./adaptive_recurrent_int4_refactor/logs/<baseline-run-id>.summary.json
./scripts/runpod_refactor_train.sh kv2
```

8xH100 scale-up:

```bash
NPROC_PER_NODE=8 MAX_WALLCLOCK_SECONDS=600 ./scripts/runpod_refactor_train.sh scale8
```

## Outputs To Inspect

- `adaptive_recurrent_int4_refactor/logs/<run_id>.train.log`
- `adaptive_recurrent_int4_refactor/logs/<run_id>.summary.json`
- `adaptive_recurrent_int4_refactor/records/track_non_record_16mb/<run_id>/` when candidate gating passes

## Notes

- Always run the refactor package from `adaptive_recurrent_int4_refactor/`, not from the repo root.
- The helper scripts use explicit env variables per run rather than sourcing `.env` files.
- Candidate runs require `PROMOTION_BASELINE_SUMMARY_PATH`.
- Only move to `8xH100 SXM` after `preflight`, `smoke`, `baseline`, and at least one candidate run are stable on `1xH100 SXM`.
