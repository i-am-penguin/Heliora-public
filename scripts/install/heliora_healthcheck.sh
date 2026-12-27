#!/usr/bin/env bash
# Post-boot Heliora health check. Auto-rolls back when --auto-rollback is set
# and the check fails.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" >/dev/null && pwd)"
# shellcheck source=heliora_common.sh
source "${SCRIPT_DIR}/heliora_common.sh"

BOOT_MODE=0
AUTO_ROLLBACK=0
WAIT_S=90
TIMEOUT_S=45

usage() {
  cat << 'EOF'
Heliora health check

Usage:
  heliora_healthcheck.sh [options]

Options:
  --boot             Wait for openpilot to come up after boot
  --auto-rollback    If the check fails, restore backup or reinstall device
  --wait SEC         Seconds to wait for manager in --boot mode (default: 90)
  --timeout SEC      Seconds to wait for cereal messages (default: 45)
  --dry-run          Run checks only; never roll back
  -h, --help         Show this help
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --boot)
      BOOT_MODE=1
      shift
      ;;
    --auto-rollback)
      AUTO_ROLLBACK=1
      shift
      ;;
    --wait)
      [[ $# -ge 2 ]] || heliora_die "--wait requires a value"
      WAIT_S="$2"
      shift 2
      ;;
    --timeout)
      [[ $# -ge 2 ]] || heliora_die "--timeout requires a value"
      TIMEOUT_S="$2"
      shift 2
      ;;
    --dry-run)
      export HELIORA_DRY_RUN=1
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      heliora_die "unknown argument: $1"
      ;;
  esac
done

heliora_ensure_deploy_dir
heliora_log "health check starting (boot=${BOOT_MODE}, auto_rollback=${AUTO_ROLLBACK})"

wait_for_manager() {
  local deadline now
  deadline=$(( $(date +%s) + WAIT_S ))
  while true; do
    if pgrep -f "manager.py" >/dev/null 2>&1; then
      heliora_log "manager.py is running"
      return 0
    fi
    now="$(date +%s)"
    if (( now >= deadline )); then
      heliora_log "manager.py did not start within ${WAIT_S}s"
      return 1
    fi
    sleep 2
  done
}

run_python_check() {
  local py="${SCRIPT_DIR}/heliora_healthcheck.py"
  local openpilot="${HELIORA_OPENPILOT_DIR}"
  [[ -f "${py}" ]] || py="${HELIORA_DEPLOY_DIR}/heliora_healthcheck.py"
  [[ -f "${py}" ]] || heliora_die "heliora_healthcheck.py not found"

  export PYTHONPATH="${openpilot}${PYTHONPATH:+:${PYTHONPATH}}"
  if [[ -x "${openpilot}/.venv/bin/python3" ]]; then
    "${openpilot}/.venv/bin/python3" "${py}" --timeout "${TIMEOUT_S}" --allow-pgrep-fallback
  else
    python3 "${py}" --timeout "${TIMEOUT_S}" --allow-pgrep-fallback
  fi
}

rollback_count() {
  if [[ -f "${HELIORA_ROLLBACK_COUNT_FILE}" ]]; then
    tr -d '[:space:]' < "${HELIORA_ROLLBACK_COUNT_FILE}"
  else
    printf '0\n'
  fi
}

do_auto_rollback() {
  local count
  count="$(rollback_count)"
  if [[ "${count}" =~ ^[0-9]+$ ]] && (( count >= 1 )); then
    heliora_log "auto-rollback already ran once; refusing to loop"
    return 1
  fi
  if heliora_is_dry_run; then
    heliora_log "DRY-RUN: would auto-rollback after failed health check"
    return 0
  fi
  printf '1\n' > "${HELIORA_ROLLBACK_COUNT_FILE}"
  rm -f "${HELIORA_PENDING_HEALTHCHECK}"
  heliora_log "health check failed; starting automatic rollback"
  local rollback="${SCRIPT_DIR}/heliora_rollback.sh"
  [[ -x "${rollback}" ]] || rollback="${HELIORA_DEPLOY_DIR}/heliora_rollback.sh"
  bash "${rollback}"
}

if (( BOOT_MODE == 1 )); then
  if [[ ! -f "${HELIORA_PENDING_HEALTHCHECK}" && "${HELIORA_FORCE_HEALTHCHECK:-0}" != "1" ]]; then
    heliora_log "no pending health check; exiting"
    exit 0
  fi
  # Give manager a moment to spawn children after boot.
  sleep 5
  if ! wait_for_manager; then
    if (( AUTO_ROLLBACK == 1 )); then
      do_auto_rollback
    fi
    exit 1
  fi
  # Extra settle time so pandad can publish pandaStates.
  sleep 10
fi

set +e
run_python_check
status=$?
set -e

if (( status == 0 )); then
  heliora_log "health check passed"
  if ! heliora_is_dry_run; then
    rm -f "${HELIORA_PENDING_HEALTHCHECK}"
  fi
  heliora_write_state "healthy"
  exit 0
fi

heliora_log "health check failed with status ${status}"
heliora_write_state "unhealthy"
if (( AUTO_ROLLBACK == 1 )); then
  do_auto_rollback
fi
exit 1
