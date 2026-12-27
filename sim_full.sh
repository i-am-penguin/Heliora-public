#!/usr/bin/env bash
set -euo pipefail

# Usage:
#   ./sim_full.sh <branch> [--count 1000] [--backend auto|controls|metadrive|carla] [--perception perfect|realistic] [--multicam] [--resume] [--workers 4]
#   ./sim_full.sh --compare <base.json> <cand.json> [--compare-out <out.md>]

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

if [ "${1:-}" = "--compare" ]; then
  export PYTHONPATH="$REPO_ROOT:${PYTHONPATH:-}"
  exec "$VENV_PY" "$REPO_ROOT/tools/heliora_sim/batch_runner.py" "$@"
fi

BRANCH="${1:-master}"
if [ $# -gt 0 ]; then
  shift
fi

git -C "$REPO_ROOT" fetch --depth=50 origin "$BRANCH:refs/remotes/origin/$BRANCH" --quiet 2>/dev/null || true

REF="$BRANCH"
if git -C "$REPO_ROOT" rev-parse --verify "refs/remotes/origin/$BRANCH" >/dev/null 2>&1; then
  REF="origin/$BRANCH"
elif ! git -C "$REPO_ROOT" rev-parse --verify "$BRANCH" >/dev/null 2>&1; then
  echo "Error: branch or ref '$BRANCH' not found locally or on origin." >&2
  exit 2
fi

WT_DIR="$(mktemp -d /tmp/heliora-simfull-wt-XXXXXX)"
cleanup() {
  git -C "$REPO_ROOT" worktree remove --force "$WT_DIR" >/dev/null 2>&1 || rm -rf "$WT_DIR"
}
trap cleanup EXIT

git -C "$REPO_ROOT" worktree add --detach --quiet "$WT_DIR" "$REF"

# openpilot/opendbc controls load from the target worktree. The batch runner
# then prepends this checkout so every branch is scored with the same simulator.
export HELIORA_TARGET_REPO="$WT_DIR"
export HELIORA_SIM_ROOT="$REPO_ROOT"
export PYTHONPATH="$WT_DIR:$WT_DIR/opendbc_repo:$REPO_ROOT"

"$VENV_PY" "$REPO_ROOT/tools/heliora_sim/batch_runner.py" \
  --branch "$BRANCH" \
  --target-repo "$WT_DIR" \
  --out-dir "$REPO_ROOT/sim_reports_full" \
  "$@"
