#!/usr/bin/env bash
set -euo pipefail

BRANCH="${1:-master}"
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENV_PY="${HELIORA_SIM_PYTHON:-}"
if [ -z "$VENV_PY" ] || [ ! -x "$VENV_PY" ]; then
  if [ -x "$REPO_ROOT/.venv/bin/python" ]; then
    VENV_PY="$REPO_ROOT/.venv/bin/python"
  elif [ -x /workspace/heliora-sim-venv/bin/python ]; then
    VENV_PY="/workspace/heliora-sim-venv/bin/python"
  else
    VENV_PY="$(command -v python3)"
  fi
fi

# Fetch requested branch from origin (works even on single-branch shallow clones)
git -C "$REPO_ROOT" fetch --depth=50 origin "$BRANCH:refs/remotes/origin/$BRANCH" --quiet 2>/dev/null || true

REF="$BRANCH"
if git -C "$REPO_ROOT" rev-parse --verify "refs/remotes/origin/$BRANCH" >/dev/null 2>&1; then
  REF="origin/$BRANCH"
elif ! git -C "$REPO_ROOT" rev-parse --verify "$BRANCH" >/dev/null 2>&1; then
  echo "Error: branch or ref '$BRANCH' not found locally or on origin." >&2
  exit 2
fi

WT_DIR="$(mktemp -d /tmp/heliora-sim-wt-XXXXXX)"
cleanup() {
  git -C "$REPO_ROOT" worktree remove --force "$WT_DIR" >/dev/null 2>&1 || rm -rf "$WT_DIR"
}
trap cleanup EXIT

git -C "$REPO_ROOT" worktree add --detach --quiet "$WT_DIR" "$REF"

export PYTHONPATH="$WT_DIR:$WT_DIR/opendbc_repo:$REPO_ROOT"

"$VENV_PY" "$REPO_ROOT/tools/heliora_sim/runner.py" \
  --branch "$BRANCH" \
  --target-repo "$WT_DIR" \
  --out-dir "$REPO_ROOT/sim_reports"
