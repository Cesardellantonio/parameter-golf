#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

STEP="${1:-smoke}"
shift || true

export DATA_PATH="${DATA_PATH:-./data/datasets/fineweb10B_sp1024}"
export TOKENIZER_PATH="${TOKENIZER_PATH:-./data/tokenizers/fineweb_1024_bpe.model}"
export ARTIFACT_BUDGET_BYTES="${ARTIFACT_BUDGET_BYTES:-16000000}"
export SUBMISSION_TRACK="${SUBMISSION_TRACK:-non_record_16mb}"
export RUN_ID="${RUN_ID:-${STEP}_$(date -u +%Y%m%dT%H%M%SZ)}"

NPROC_PER_NODE="${NPROC_PER_NODE:-1}"

case "$STEP" in
  smoke)
    export RUN_MODE="${RUN_MODE:-smoke}"
    export ABLATION="${ABLATION:-recurrent_int4_qat_cache}"
    export WRITE_SUBMISSION_PACKAGE="${WRITE_SUBMISSION_PACKAGE:-0}"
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
  scale8)
    export RUN_MODE="${RUN_MODE:-full}"
    export ABLATION="${ABLATION:-recurrent_int4_qat_cache}"
    export WRITE_SUBMISSION_PACKAGE="${WRITE_SUBMISSION_PACKAGE:-0}"
    export MAX_WALLCLOCK_SECONDS="${MAX_WALLCLOCK_SECONDS:-600}"
    NPROC_PER_NODE="${NPROC_PER_NODE:-8}"
    ;;
  *)
    echo "Unknown step: $STEP" >&2
    echo "Usage: $0 {smoke|baseline|candidate|scale8}" >&2
    exit 1
    ;;
esac

echo "Running step=$STEP run_id=$RUN_ID ablation=${ABLATION:-} nproc_per_node=$NPROC_PER_NODE"
echo "DATA_PATH=$DATA_PATH"
echo "TOKENIZER_PATH=$TOKENIZER_PATH"

exec torchrun --standalone --nproc_per_node="$NPROC_PER_NODE" train_gpt.py "$@"
