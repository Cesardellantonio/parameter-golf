#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

BRANCH="${1:-codex/runpod-adaptive-recurrent-int4}"
REMOTE_NAME="${REMOTE_NAME:-fork}"
FORK_OWNER="${FORK_OWNER:-Cesardellantonio}"

if ! command -v gh >/dev/null 2>&1; then
  echo "gh CLI is required" >&2
  exit 1
fi

if ! gh auth status >/dev/null 2>&1; then
  echo "gh auth is required" >&2
  exit 1
fi

if ! git diff --quiet || ! git diff --cached --quiet; then
  echo "Working tree is dirty. Commit or stash before running this helper." >&2
  exit 1
fi

if ! gh repo view "${FORK_OWNER}/parameter-golf" >/dev/null 2>&1; then
  gh repo fork openai/parameter-golf --remote --remote-name "$REMOTE_NAME" --default-branch-only
elif ! git remote get-url "$REMOTE_NAME" >/dev/null 2>&1; then
  git remote add "$REMOTE_NAME" "https://github.com/${FORK_OWNER}/parameter-golf.git"
fi

current_branch="$(git branch --show-current)"
if [[ "$current_branch" != "$BRANCH" ]]; then
  if git show-ref --verify --quiet "refs/heads/$BRANCH"; then
    git checkout "$BRANCH"
  else
    git checkout -b "$BRANCH"
  fi
fi

git push -u "$REMOTE_NAME" "$BRANCH"
echo "Fork remote: $(git remote get-url "$REMOTE_NAME")"
echo "Branch pushed: $BRANCH"
