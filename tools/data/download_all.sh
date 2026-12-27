#!/usr/bin/env bash
# Heliora public driving-data downloader - Linux / WSL wrapper.
#   bash tools/data/download_all.sh --dry-run
#   bash tools/data/download_all.sh --only comma2k19,argoverse2 --max-gb 200
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PY="${PYTHON:-python3}"
if ! "$PY" -c "import requests, yaml" >/dev/null 2>&1; then
  echo "Installing Python dependencies..."
  "$PY" -m pip install --user -r "$HERE/requirements.txt" || "$PY" -m pip install -r "$HERE/requirements.txt"
fi
exec "$PY" "$HERE/download_all.py" "$@"
