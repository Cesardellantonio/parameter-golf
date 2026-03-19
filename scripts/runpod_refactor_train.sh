#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PACKAGE_ROOT="$ROOT/adaptive_recurrent_int4_refactor"
STEP="${1:-smoke}"
shift || true

VENV_PYTHON="${VENV_PYTHON:-/tmp/ari4-venv/bin/python}"
NPROC_PER_NODE="${NPROC_PER_NODE:-1}"

if [[ ! -x "$VENV_PYTHON" ]]; then
  echo "Missing Python at $VENV_PYTHON. Run ./scripts/runpod_refactor_bootstrap.sh first." >&2
  exit 1
fi

if [[ ! -d "$PACKAGE_ROOT" ]]; then
  echo "Missing package root: $PACKAGE_ROOT" >&2
  exit 1
fi

export DATA_PATH="${DATA_PATH:-$ROOT/data/datasets/fineweb10B_sp1024}"
export TOKENIZER_PATH="${TOKENIZER_PATH:-$ROOT/data/tokenizers/fineweb_1024_bpe.model}"
export ARTIFACT_BUDGET_BYTES="${ARTIFACT_BUDGET_BYTES:-16000000}"
export SUBMISSION_TRACK="${SUBMISSION_TRACK:-non_record_16mb}"
export RUN_ID="${RUN_ID:-${STEP}_$(date -u +%Y%m%dT%H%M%SZ)}"

cd "$PACKAGE_ROOT"

case "$STEP" in
  preflight)
    "$VENV_PYTHON" -m pytest -q
    exec "$VENV_PYTHON" run_training.py --print-config
    ;;
  smoke)
    export RUN_MODE="${RUN_MODE:-smoke}"
    export ABLATION="${ABLATION:-recurrent_int4_qat_cache}"
    export WRITE_SUBMISSION_PACKAGE="${WRITE_SUBMISSION_PACKAGE:-0}"
    export VAL_BATCH_SIZE="${VAL_BATCH_SIZE:-65536}"
    ;;
  baseline)
    export RUN_MODE="${RUN_MODE:-ablation}"
    export ABLATION="${ABLATION:-recurrent}"
    export WRITE_SUBMISSION_PACKAGE="${WRITE_SUBMISSION_PACKAGE:-0}"
    ;;
  candidate)
    export RUN_MODE="${RUN_MODE:-ablation}"
    export ABLATION="${ABLATION:-recurrent_int4_qat_cache}"
    export WRITE_SUBMISSION_PACKAGE="${WRITE_SUBMISSION_PACKAGE:-1}"
    : "${PROMOTION_BASELINE_SUMMARY_PATH:?Set PROMOTION_BASELINE_SUMMARY_PATH for candidate runs}"
    ;;
  kv2|candidate-kv2)
    export RUN_MODE="${RUN_MODE:-ablation}"
    export ABLATION="${ABLATION:-recurrent_kv2_fallback}"
    export WRITE_SUBMISSION_PACKAGE="${WRITE_SUBMISSION_PACKAGE:-1}"
    : "${PROMOTION_BASELINE_SUMMARY_PATH:?Set PROMOTION_BASELINE_SUMMARY_PATH for kv2 runs}"
    ;;
  scale8)
    export RUN_MODE="${RUN_MODE:-full}"
    export ABLATION="${ABLATION:-recurrent_int4_qat_cache}"
    export WRITE_SUBMISSION_PACKAGE="${WRITE_SUBMISSION_PACKAGE:-0}"
    export MAX_WALLCLOCK_SECONDS="${MAX_WALLCLOCK_SECONDS:-600}"
    NPROC_PER_NODE="${NPROC_PER_NODE:-8}"
    ;;
  *)
    echo "Unknown step: $STEP" >&2
    echo "Usage: $0 {preflight|smoke|baseline|candidate|kv2|scale8}" >&2
    exit 1
    ;;
esac

echo "Running package step=$STEP run_id=$RUN_ID ablation=${ABLATION:-} nproc_per_node=$NPROC_PER_NODE"
echo "DATA_PATH=$DATA_PATH"
echo "TOKENIZER_PATH=$TOKENIZER_PATH"
echo "PACKAGE_ROOT=$PACKAGE_ROOT"

if [[ "$STEP" == "scale8" ]]; then
  exec "$VENV_PYTHON" -m torch.distributed.run --standalone --nproc_per_node="$NPROC_PER_NODE" run_training.py "$@"
fi

exec "$VENV_PYTHON" run_training.py "$@"
