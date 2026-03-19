# Runpod Workflow For The Modified Trainer

This repo contains a modified CUDA-only `train_gpt.py` with the adaptive recurrent/int4 workflow.

## Local Prereqs

1. GitHub CLI must be logged in.
2. Your SSH public key should already exist at `~/.ssh/id_ed25519.pub`.
3. The working tree should be committed before pushing to your fork.

## Create Fork And Push Branch

Use the helper:

```bash
cd parameter-golf
./scripts/prepare_runpod_fork.sh codex/runpod-adaptive-recurrent-int4
```

That helper will:

- create `Cesardellantonio/parameter-golf` if it does not exist,
- add the fork as remote `fork`,
- create or switch to `codex/runpod-adaptive-recurrent-int4`,
- push the branch to the fork.

## Add SSH Key To Runpod

Copy the public key:

```bash
cat ~/.ssh/id_ed25519.pub
```

Then in Runpod:

1. Open Settings.
2. Add the public key under SSH Keys.
3. Save before launching the pod.

## Launch The Pod

Use the official Parameter Golf Runpod template from the README and choose a 1xH100 pod first.
Enable SSH terminal access and keep the other template defaults.

## Bootstrap The Pod

After the pod is ready, SSH in and run:

```bash
cd /workspace
git clone https://github.com/Cesardellantonio/parameter-golf.git
cd parameter-golf
git checkout codex/runpod-adaptive-recurrent-int4
python3 data/cached_challenge_fineweb.py --variant sp1024 --train-shards 1
```

Verify the pod is on the right code:

```bash
git remote -v
git branch --show-current
rg -n "Adaptive Experiment Harness" README.md
```

## Run Standard Steps

Smoke:

```bash
./scripts/runpod_train.sh smoke
```

Baseline reference:

```bash
./scripts/runpod_train.sh baseline
```

Candidate package run:

```bash
export PROMOTION_BASELINE_SUMMARY_PATH=./logs/<baseline-run-id>.summary.json
./scripts/runpod_train.sh candidate
```

8xH100 scale-up:

```bash
NPROC_PER_NODE=8 MAX_WALLCLOCK_SECONDS=600 ./scripts/runpod_train.sh scale8
```

## Outputs To Inspect

- `logs/<run_id>.train.log`
- `logs/<run_id>.summary.json`
- `records/track_non_record_16mb/<date>_<run_name>/` when candidate gating passes

## Notes

- `train_gpt.py` is CUDA-only; do not use this workflow on the Mac.
- Candidate packaging requires `PROMOTION_BASELINE_SUMMARY_PATH`.
- Only move to 8xH100 after the 1xH100 smoke and ablation flow is stable.
