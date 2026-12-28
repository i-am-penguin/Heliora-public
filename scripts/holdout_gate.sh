#!/usr/bin/env bash
# Non-holdout traffic-control gate. Uses the same ISO harsh-brake limits as
# scripts/holdout_gate.py. Never fetches or reads sealed holdout packs or user-drives-v1.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

for arg in "$@"; do
  lowered="$(printf '%s' "$arg" | tr '[:upper:]' '[:lower:]')"
  case "$lowered" in
    *sealed-holdout*|*sealed_holdout*|*holdout-pack*|*holdout_pack*|*user-drives-v1*|*user_drives_v1*)
      echo "REFUSE: sealed holdout / user-drives-v1 packs are not readable here." >&2
      exit 3
      ;;
  esac
done

if [ -n "${HELIORA_HOLDOUT_PACK:-}" ] || [ -n "${HELIORA_USER_DRIVES_V1:-}" ]; then
  echo "REFUSE: sealed holdout environment variables are set; this gate will not open them." >&2
  exit 3
fi

VENV_PY="${HELIORA_SIM_PYTHON:-}"
if [ -z "$VENV_PY" ] || [ ! -x "$VENV_PY" ]; then
  if [ -x "$REPO_ROOT/.venv/bin/python" ]; then
    VENV_PY="$REPO_ROOT/.venv/bin/python"
  else
    VENV_PY="$(command -v python3)"
  fi
fi

export PYTHONPATH="$REPO_ROOT:$REPO_ROOT/opendbc_repo:${PYTHONPATH:-}"

SUITE="${1:-traffic}"
shift || true

case "$SUITE" in
  traffic|traffic-control)
    exec "$VENV_PY" "$REPO_ROOT/tools/heliora_sim/traffic_control_scenarios.py" "$@"
    ;;
  *)
    echo "Usage: scripts/holdout_gate.sh traffic [--json PATH]" >&2
    echo "Sealed holdout evaluation is intentionally unavailable in this checkout." >&2
    exit 2
    ;;
esac
