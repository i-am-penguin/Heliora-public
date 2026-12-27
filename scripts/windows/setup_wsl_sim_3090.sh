#!/usr/bin/env bash
set -euo pipefail

# Idempotent WSL2 RTX 3090 setup + full simulator launcher.
# Usage: setup_wsl_sim_3090.sh <branch> <compare_baseline_or_empty> [sim_full.sh flags...]

BRANCH="${1:-integration}"
COMPARE_BASE="${2:-}"
shift 2 || true

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
VENV_DIR="${HELIORA_WSL_VENV:-$HOME/.heliora-sim-3090-venv}"

echo "[WSL2-3090] Repo: $REPO_ROOT"
echo "[WSL2-3090] Venv: $VENV_DIR"

if [ ! -d "$VENV_DIR" ]; then
  echo "[WSL2-3090] Creating Python venv and installing MetaDrive + openpilot sim dependencies..."
  python3 -m venv "$VENV_DIR"
  "$VENV_DIR/bin/pip" install --upgrade pip wheel
  "$VENV_DIR/bin/pip" install numpy pycapnp metadrive-simulator gymnasium opencv-python-headless
fi

export HELIORA_SIM_PYTHON="$VENV_DIR/bin/python"
export OPENPILOT_SIM_GPU=1
export LD_LIBRARY_PATH="/usr/lib/wsl/lib:${LD_LIBRARY_PATH:-}"

cd "$REPO_ROOT"
chmod +x ./sim_full.sh

echo "[WSL2-3090] Running ./sim_full.sh $BRANCH $*"
./sim_full.sh "$BRANCH" "$@"

if [ -n "$COMPARE_BASE" ]; then
  echo "[WSL2-3090] Running baseline branch '$COMPARE_BASE' for comparison..."
  ./sim_full.sh "$COMPARE_BASE" "$@"
  BASE_SLUG="${COMPARE_BASE//\//__}"
  CAND_SLUG="${BRANCH//\//__}"
  ./sim_full.sh --compare \
    "$REPO_ROOT/sim_reports_full/${BASE_SLUG}_report.json" \
    "$REPO_ROOT/sim_reports_full/${CAND_SLUG}_report.json" \
    --compare-out "$REPO_ROOT/sim_reports_full/compare_${BASE_SLUG}_vs_${CAND_SLUG}.md"
fi
