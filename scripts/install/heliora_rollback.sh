#!/usr/bin/env bash
# Restore the previous openpilot tree, or reinstall the known-good device branch.
#   bash /data/heliora_deploy/heliora_rollback.sh
#   bash heliora_rollback.sh --dry-run
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" >/dev/null && pwd)"
# shellcheck source=heliora_common.sh
source "${SCRIPT_DIR}/heliora_common.sh"

DO_REBOOT=1
FORCE_DEVICE=0

usage() {
  cat << 'EOF'
Heliora rollback for comma four

Usage:
  heliora_rollback.sh [options]

Options:
  --dry-run         Print actions without swapping or rebooting
  --device          Ignore any backup and reinstall the device branch
  --no-reboot       Restore software but do not reboot
  --repo URL        Git remote used when reinstalling device
  -h, --help        Show this help
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --dry-run)
      HELIORA_DRY_RUN=1
      shift
      ;;
    --device)
      FORCE_DEVICE=1
      shift
      ;;
    --no-reboot)
      DO_REBOOT=0
      shift
      ;;
    --repo)
      [[ $# -ge 2 ]] || heliora_die "--repo requires a value"
      HELIORA_REPO_URL="$2"
      shift 2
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

heliora_need_cmd git
heliora_require_device_or_override
heliora_ensure_deploy_dir
heliora_log "Heliora rollback starting (dry_run=${HELIORA_DRY_RUN:-0}, force_device=${FORCE_DEVICE})"

restore_backup() {
  local live="${HELIORA_OPENPILOT_DIR}"
  local backup="${HELIORA_BACKUP_DIR}"
  local failed="${HELIORA_DATA_ROOT}/openpilot.heliora.failed"

  [[ -d "${backup}" ]] || return 1
  [[ -f "${backup}/launch_openpilot.sh" ]] || heliora_die "backup exists but is not a valid openpilot tree: ${backup}"

  if heliora_is_dry_run; then
    heliora_log "DRY-RUN: restore backup ${backup} -> ${live}"
    return 0
  fi

  rm -rf "${failed}"
  if [[ -d "${live}" ]]; then
    mv "${live}" "${failed}"
  fi
  if ! mv "${backup}" "${live}"; then
    heliora_log "restore failed; putting the previous live tree back"
    if [[ -d "${failed}" && ! -d "${live}" ]]; then
      mv "${failed}" "${live}" || true
    fi
    heliora_die "failed to restore backup"
  fi
  heliora_log "restored backup to ${live}; failed tree kept at ${failed}"
  return 0
}

reinstall_device() {
  heliora_log "no usable backup; reinstalling known-good branch ${HELIORA_FALLBACK_BRANCH}"
  if heliora_is_dry_run; then
    heliora_log "DRY-RUN: would clone ${HELIORA_FALLBACK_BRANCH} and swap it into place"
    return 0
  fi
  # Reuse the installer so verification, params, and swap stay consistent.
  # --no-reboot: this script decides whether to reboot.
  local installer="${SCRIPT_DIR}/heliora_install.sh"
  [[ -x "${installer}" ]] || installer="${HELIORA_DEPLOY_DIR}/heliora_install.sh"
  [[ -f "${installer}" ]] || heliora_die "heliora_install.sh not found for device reinstall"
  bash "${installer}" --branch "${HELIORA_FALLBACK_BRANCH}" --repo "${HELIORA_REPO_URL}" --no-wait --no-reboot
}

if (( FORCE_DEVICE == 0 )) && restore_backup; then
  heliora_write_state "rolled-back:backup"
else
  reinstall_device
  heliora_write_state "rolled-back:device"
fi

# A rollback should not immediately health-check-and-rollback again.
if ! heliora_is_dry_run; then
  rm -f "${HELIORA_PENDING_HEALTHCHECK}"
fi

heliora_log "rollback complete"
if (( DO_REBOOT == 1 )); then
  heliora_reboot
else
  heliora_log "reboot skipped"
fi
