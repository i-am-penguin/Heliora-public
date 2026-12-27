#!/usr/bin/env bash
# One-command Heliora installer for the comma four.
# Run over SSH as the comma user:
#   bash /data/heliora_deploy/heliora_install.sh
#   bash heliora_install.sh --dry-run
#   bash heliora_install.sh --branch release-candidate
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" >/dev/null && pwd)"
# shellcheck source=heliora_common.sh
source "${SCRIPT_DIR}/heliora_common.sh"

BRANCH="${HELIORA_DEFAULT_BRANCH}"
WAIT_FOR_ACCESS=1
DO_REBOOT=1
PRINT_KEY_ONLY=0

usage() {
  cat << 'EOF'
Heliora installer for comma four

Usage:
  heliora_install.sh [options]

Options:
  --branch NAME         Branch to install (default: release-candidate)
  --repo URL            Git remote (default: git@github.com:i-am-penguin/Heliora.git)
  --dry-run             Print actions; generate/print the deploy key; do not clone, swap, or reboot
  --print-key           Generate the deploy key if needed, print it, and exit
  --no-wait             Do not wait for GitHub deploy-key access
  --wait-timeout SEC    Seconds to wait for deploy-key access (default: 1800)
  --no-reboot           Swap and set params, but do not reboot
  --min-free-mb N       Required free space on /data (default: 3072)
  -h, --help            Show this help

Environment overrides used by tests:
  HELIORA_DATA_ROOT, HELIORA_ALLOW_NON_DEVICE, HELIORA_SKIP_ARCH_CHECK,
  HELIORA_SKIP_REBOOT, HELIORA_REPO_URL, HELIORA_DRY_RUN
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --branch)
      [[ $# -ge 2 ]] || heliora_die "--branch requires a value"
      BRANCH="$2"
      shift 2
      ;;
    --repo)
      [[ $# -ge 2 ]] || heliora_die "--repo requires a value"
      HELIORA_REPO_URL="$2"
      shift 2
      ;;
    --dry-run)
      HELIORA_DRY_RUN=1
      shift
      ;;
    --print-key)
      PRINT_KEY_ONLY=1
      shift
      ;;
    --no-wait)
      WAIT_FOR_ACCESS=0
      shift
      ;;
    --wait-timeout)
      [[ $# -ge 2 ]] || heliora_die "--wait-timeout requires a value"
      HELIORA_WAIT_TIMEOUT_S="$2"
      shift 2
      ;;
    --no-reboot)
      DO_REBOOT=0
      shift
      ;;
    --min-free-mb)
      [[ $# -ge 2 ]] || heliora_die "--min-free-mb requires a value"
      HELIORA_MIN_FREE_MB="$2"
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

if [[ "${BRANCH}" == "device" ]]; then
  heliora_log "NOTE: installing the known-good device fallback branch"
fi

heliora_need_cmd git
heliora_need_cmd ssh-keygen
heliora_need_cmd df
heliora_need_cmd awk
heliora_need_cmd file
heliora_require_device_or_override
heliora_ensure_deploy_dir

heliora_log "Heliora installer starting (branch=${BRANCH}, dry_run=${HELIORA_DRY_RUN:-0})"
heliora_log "repo=${HELIORA_REPO_URL}"
heliora_log "data root=${HELIORA_DATA_ROOT}"

ensure_deploy_key() {
  if [[ -f "${HELIORA_KEY_PATH}" && -f "${HELIORA_KEY_PATH}.pub" ]]; then
    heliora_log "deploy key already exists at ${HELIORA_KEY_PATH}"
    return 0
  fi
  heliora_log "generating read-only deploy key at ${HELIORA_KEY_PATH}"
  # Key generation is safe in dry-run: the owner needs the public key before clone.
  ssh-keygen -t ed25519 -N "" -C "heliora-deploy-comma" -f "${HELIORA_KEY_PATH}" >/dev/null
  chmod 600 "${HELIORA_KEY_PATH}"
  chmod 644 "${HELIORA_KEY_PATH}.pub"
}

print_deploy_key() {
  echo
  echo "========== Heliora deploy public key =========="
  echo "Add this as a READ-ONLY deploy key on the private Heliora GitHub repo."
  echo "GitHub: Settings -> Deploy keys -> Add deploy key. Leave 'Allow write access' unchecked."
  echo
  cat "${HELIORA_KEY_PATH}.pub"
  echo "==============================================="
  echo
}

wait_for_access() {
  local deadline now
  heliora_export_git_ssh
  heliora_log "waiting for GitHub access to ${HELIORA_REPO_URL} (branch ${BRANCH})"
  deadline=$(( $(date +%s) + HELIORA_WAIT_TIMEOUT_S ))
  while true; do
    if git ls-remote --heads "${HELIORA_REPO_URL}" "${BRANCH}" 2>/dev/null | grep -q "refs/heads/${BRANCH}"; then
      heliora_log "GitHub access confirmed for branch ${BRANCH}"
      return 0
    fi
    now="$(date +%s)"
    if (( now >= deadline )); then
      heliora_die "timed out waiting for deploy-key access after ${HELIORA_WAIT_TIMEOUT_S}s"
    fi
    heliora_log "no access yet; add the deploy key, then wait. Retrying in ${HELIORA_WAIT_INTERVAL_S}s..."
    sleep "${HELIORA_WAIT_INTERVAL_S}"
  done
}

clone_branch() {
  heliora_export_git_ssh
  if [[ -d "${HELIORA_STAGING_DIR}" ]]; then
    heliora_log "removing leftover staging tree ${HELIORA_STAGING_DIR}"
    heliora_run rm -rf "${HELIORA_STAGING_DIR}"
  fi
  heliora_log "cloning ${BRANCH} to ${HELIORA_STAGING_DIR}"
  if heliora_is_dry_run; then
    heliora_log "DRY-RUN: git clone --branch ${BRANCH} --single-branch --depth 1 ${HELIORA_REPO_URL} ${HELIORA_STAGING_DIR}"
    return 0
  fi
  git clone --branch "${BRANCH}" --single-branch --depth 1 "${HELIORA_REPO_URL}" "${HELIORA_STAGING_DIR}"
}

set_heliora_params() {
  # Keep the stock updater from replacing this private fork.
  heliora_put_param "DisableUpdates" "1"
  heliora_put_param "IsMetric" "1"
  heliora_put_param "HelioraUAE" "1"
  heliora_put_param "HelioraLateralBuffer" "0"
  heliora_put_param "CameraOffset" "0.0"
  heliora_put_param "HelioraUAESpeedLimitControl" "0"
  heliora_put_param "HelioraUAESpeedLimitOffsetKph" "0"
  heliora_put_param "HelioraUAECurveSlowdown" "0"
  heliora_put_param "SshEnabled" "1"
}

ensure_deploy_key
print_deploy_key

if (( PRINT_KEY_ONLY == 1 )); then
  heliora_log "print-key complete"
  exit 0
fi

if heliora_is_dry_run; then
  heliora_log "DRY-RUN: would wait for access, clone, verify, swap, set params, install health check, reboot"
  heliora_check_free_space "${HELIORA_DATA_ROOT}" "${HELIORA_MIN_FREE_MB}" || true
  heliora_copy_deploy_scripts "${SCRIPT_DIR}"
  heliora_write_state "dry-run"
  heliora_log "dry-run complete; no software was changed"
  exit 0
fi

if (( WAIT_FOR_ACCESS == 1 )); then
  wait_for_access
else
  heliora_export_git_ssh
fi

heliora_check_free_space "${HELIORA_DATA_ROOT}" "${HELIORA_MIN_FREE_MB}"
clone_branch
heliora_verify_prebuilt "${HELIORA_STAGING_DIR}" "${BRANCH}"
heliora_copy_deploy_scripts "${SCRIPT_DIR}"
heliora_install_boot_hook "${HELIORA_STAGING_DIR}"
heliora_atomic_swap "${HELIORA_OPENPILOT_DIR}" "${HELIORA_STAGING_DIR}" "${HELIORA_BACKUP_DIR}" "${HELIORA_BACKUP_PREV_DIR}"
set_heliora_params

if heliora_is_dry_run; then
  :
else
  printf '1\n' > "${HELIORA_PENDING_HEALTHCHECK}"
  printf '0\n' > "${HELIORA_ROLLBACK_COUNT_FILE}"
fi
heliora_write_state "installed:${BRANCH}"

heliora_log "install complete. After reboot the health check will confirm processes, panda safety, and faults."
heliora_log "If the health check fails, Heliora automatically rolls back to the backup or the device branch."

if (( DO_REBOOT == 1 )); then
  heliora_reboot
else
  heliora_log "reboot skipped; reboot the comma to start Heliora"
fi
