#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VENV_DIR="${VENV_DIR:-/tmp/ari4-venv}"

cd "$ROOT"

python3 -m venv --system-site-packages "$VENV_DIR"
"$VENV_DIR/bin/pip" install pytest >/dev/null

echo "Refactor package bootstrap complete."
echo "Repo root: $ROOT"
echo "Package root: $ROOT/adaptive_recurrent_int4_refactor"
echo "Python: $VENV_DIR/bin/python"
