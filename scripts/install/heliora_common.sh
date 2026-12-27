#!/usr/bin/env bash
# Shared helpers for Heliora on-device install, rollback, and health check.
# Sourced by the other scripts in this directory. Do not execute directly.

# Paths. Override HELIORA_DATA_ROOT for dry-run tests off the comma.
HELIORA_DATA_ROOT="${HELIORA_DATA_ROOT:-/data}"
HELIORA_DEPLOY_DIR="${HELIORA_DEPLOY_DIR:-${HELIORA_DATA_ROOT}/heliora_deploy}"
HELIORA_OPENPILOT_DIR="${HELIORA_OPENPILOT_DIR:-${HELIORA_DATA_ROOT}/openpilot}"
HELIORA_STAGING_DIR="${HELIORA_STAGING_DIR:-${HELIORA_DATA_ROOT}/openpilot.heliora}"
HELIORA_BACKUP_DIR="${HELIORA_BACKUP_DIR:-${HELIORA_DATA_ROOT}/openpilot.heliora.bak}"
HELIORA_BACKUP_PREV_DIR="${HELIORA_BACKUP_PREV_DIR:-${HELIORA_DATA_ROOT}/openpilot.heliora.bak.prev}"
HELIORA_PARAMS_DIR="${HELIORA_PARAMS_DIR:-${HELIORA_DATA_ROOT}/params/d}"
HELIORA_KEY_PATH="${HELIORA_KEY_PATH:-${HELIORA_DEPLOY_DIR}/id_ed25519}"
HELIORA_KNOWN_HOSTS="${HELIORA_KNOWN_HOSTS:-${HELIORA_DEPLOY_DIR}/known_hosts}"
HELIORA_LOG_FILE="${HELIORA_LOG_FILE:-${HELIORA_DEPLOY_DIR}/install.log}"
HELIORA_STATE_FILE="${HELIORA_STATE_FILE:-${HELIORA_DEPLOY_DIR}/state}"
HELIORA_PENDING_HEALTHCHECK="${HELIORA_PENDING_HEALTHCHECK:-${HELIORA_DEPLOY_DIR}/pending_healthcheck}"
HELIORA_ROLLBACK_COUNT_FILE="${HELIORA_ROLLBACK_COUNT_FILE:-${HELIORA_DEPLOY_DIR}/rollback_count}"
HELIORA_HEALTH_LOG="${HELIORA_HEALTH_LOG:-${HELIORA_DEPLOY_DIR}/healthcheck.log}"

HELIORA_REPO_URL="${HELIORA_REPO_URL:-git@github.com:i-am-penguin/Heliora.git}"
HELIORA_DEFAULT_BRANCH="${HELIORA_DEFAULT_BRANCH:-release-candidate}"
HELIORA_FALLBACK_BRANCH="${HELIORA_FALLBACK_BRANCH:-device}"
HELIORA_MIN_FREE_MB="${HELIORA_MIN_FREE_MB:-3072}"
HELIORA_WAIT_TIMEOUT_S="${HELIORA_WAIT_TIMEOUT_S:-1800}"
HELIORA_WAIT_INTERVAL_S="${HELIORA_WAIT_INTERVAL_S:-10}"

# Known-good source commits for the two prebuilt branches.
HELIORA_DEVICE_SRC_COMMIT="8acf04083f23506c550aec6d19a8725c7c90a737"
HELIORA_RC_SRC_COMMIT="8f0cd5bff7300845e0e3176f3fb9e28f3e5abfb6"

heliora_log() {
  local msg="$*"
  local ts
  ts="$(date -u '+%Y-%m-%dT%H:%M:%SZ')"
  printf '[%s] %s\n' "${ts}" "${msg}"
  if [[ -d "${HELIORA_DEPLOY_DIR}" ]]; then
    printf '[%s] %s\n' "${ts}" "${msg}" >> "${HELIORA_LOG_FILE}" || true
  fi
}

heliora_die() {
  heliora_log "ERROR: $*"
  exit 1
}

heliora_is_dry_run() {
  [[ "${HELIORA_DRY_RUN:-0}" == "1" ]]
}

heliora_run() {
  if heliora_is_dry_run; then
    heliora_log "DRY-RUN: $*"
    return 0
  fi
  heliora_log "RUN: $*"
  "$@"
}

heliora_need_cmd() {
  local cmd="$1"
  command -v "${cmd}" >/dev/null 2>&1 || heliora_die "required command not found: ${cmd}"
}

heliora_ensure_deploy_dir() {
  if heliora_is_dry_run && [[ ! -d "${HELIORA_DEPLOY_DIR}" ]]; then
    heliora_log "DRY-RUN: mkdir -p ${HELIORA_DEPLOY_DIR}"
    mkdir -p "${HELIORA_DEPLOY_DIR}"
  else
    mkdir -p "${HELIORA_DEPLOY_DIR}"
  fi
  chmod 700 "${HELIORA_DEPLOY_DIR}" || true
}

heliora_on_comma() {
  [[ -f /AGNOS ]] || [[ -d /data && "$(uname -m)" == "aarch64" ]]
}

heliora_require_device_or_override() {
  if [[ "${HELIORA_ALLOW_NON_DEVICE:-0}" == "1" ]]; then
    return 0
  fi
  heliora_on_comma || heliora_die "this script must run on the comma four (or set HELIORA_ALLOW_NON_DEVICE=1 for tests)"
}

heliora_git_ssh_command() {
  printf 'ssh -i %q -o IdentitiesOnly=yes -o StrictHostKeyChecking=accept-new -o UserKnownHostsFile=%q' \
    "${HELIORA_KEY_PATH}" "${HELIORA_KNOWN_HOSTS}"
}

heliora_export_git_ssh() {
  if [[ "${HELIORA_REPO_URL}" == git@* ]] || [[ "${HELIORA_REPO_URL}" == ssh://* ]]; then
    export GIT_SSH_COMMAND
    GIT_SSH_COMMAND="$(heliora_git_ssh_command)"
  fi
}

heliora_free_mb() {
  local path="$1"
  df -Pm "${path}" | awk 'NR==2 {print $4}'
}

heliora_check_free_space() {
  local path="$1"
  local need_mb="$2"
  local free_mb
  free_mb="$(heliora_free_mb "${path}")"
  [[ -n "${free_mb}" ]] || heliora_die "could not read free space for ${path}"
  heliora_log "free space on ${path}: ${free_mb} MiB (need ${need_mb} MiB)"
  if (( free_mb < need_mb )); then
    heliora_die "not enough free space on ${path}: ${free_mb} MiB available, ${need_mb} MiB required"
  fi
}

heliora_expected_src_commit() {
  local branch="$1"
  case "${branch}" in
    device) printf '%s\n' "${HELIORA_DEVICE_SRC_COMMIT}" ;;
    release-candidate) printf '%s\n' "${HELIORA_RC_SRC_COMMIT}" ;;
    *) printf '\n' ;;
  esac
}

heliora_read_src_commit() {
  local tree="$1"
  if [[ -f "${tree}/git_src_commit" ]]; then
    tr -d '[:space:]' < "${tree}/git_src_commit"
  else
    printf '\n'
  fi
}

heliora_is_aarch64_elf() {
  local path="$1"
  local info
  [[ -e "${path}" ]] || return 1
  info="$(file -b "${path}" 2>/dev/null || true)"
  [[ "${info}" == *"ARM aarch64"* ]] || [[ "${info}" == *"ARM64"* ]]
}

heliora_verify_prebuilt() {
  local tree="$1"
  local branch="$2"
  local src expected sample missing=0

  [[ -d "${tree}" ]] || heliora_die "clone directory missing: ${tree}"
  [[ -f "${tree}/launch_openpilot.sh" ]] || heliora_die "${tree} is not an openpilot tree (launch_openpilot.sh missing)"
  [[ -f "${tree}/prebuilt" ]] || heliora_die "${tree} is not a prebuilt image (prebuilt marker missing)"
  [[ -f "${tree}/git_src_commit" ]] || heliora_die "${tree} is missing git_src_commit"

  src="$(heliora_read_src_commit "${tree}")"
  [[ -n "${src}" ]] || heliora_die "git_src_commit is empty in ${tree}"
  heliora_log "git_src_commit=${src}"

  expected="$(heliora_expected_src_commit "${branch}")"
  if [[ -n "${expected}" && "${src}" != "${expected}" ]]; then
    heliora_die "git_src_commit mismatch for branch ${branch}: got ${src}, expected ${expected}"
  fi

  if [[ "${HELIORA_SKIP_ARCH_CHECK:-0}" == "1" ]]; then
    heliora_log "skipping aarch64 architecture checks (HELIORA_SKIP_ARCH_CHECK=1)"
    return 0
  fi

  local samples=(
    "${tree}/openpilot/common/libparams_c.so"
    "${tree}/openpilot/system/camerad/camerad"
    "${tree}/openpilot/selfdrive/pandad/pandad"
  )
  for sample in "${samples[@]}"; do
    if [[ ! -e "${sample}" ]]; then
      heliora_log "WARNING: expected binary missing: ${sample}"
      missing=1
      continue
    fi
    if ! heliora_is_aarch64_elf "${sample}"; then
      heliora_die "architecture check failed for ${sample}: $(file -b "${sample}")"
    fi
    heliora_log "aarch64 OK: ${sample}"
  done
  if (( missing == 1 )); then
    heliora_die "one or more required aarch64 binaries are missing from ${tree}"
  fi
}

heliora_put_param() {
  local key="$1"
  local value="$2"
  local dest="${HELIORA_PARAMS_DIR}/${key}"
  if heliora_is_dry_run; then
    heliora_log "DRY-RUN: set param ${key}=${value}"
    return 0
  fi
  mkdir -p "${HELIORA_PARAMS_DIR}"
  printf '%s' "${value}" > "${dest}"
  heliora_log "set param ${key}=${value}"
}

heliora_write_state() {
  local value="$1"
  if heliora_is_dry_run; then
    heliora_log "DRY-RUN: state=${value}"
    return 0
  fi
  printf '%s\n' "${value}" > "${HELIORA_STATE_FILE}"
}

heliora_install_boot_hook() {
  local tree="$1"
  local launch="${tree}/launch_chffrplus.sh"
  local marker="HELIORA_HEALTHCHECK_HOOK"
  [[ -f "${launch}" ]] || heliora_die "cannot install boot hook: ${launch} missing"
  if grep -q "${marker}" "${launch}"; then
    heliora_log "boot hook already present in ${launch}"
    return 0
  fi
  if heliora_is_dry_run; then
    heliora_log "DRY-RUN: install health-check boot hook into ${launch}"
    return 0
  fi
  # Insert after the shebang. The hook lives outside the openpilot tree so a
  # later swap still finds the same health-check scripts.
  local tmp
  tmp="$(mktemp)"
  {
    IFS= read -r first
    printf '%s\n' "${first}"
    cat << 'EOF'
# HELIORA_HEALTHCHECK_HOOK
if [ -x /data/heliora_deploy/heliora_healthcheck.sh ] && [ -f /data/heliora_deploy/pending_healthcheck ]; then
  /data/heliora_deploy/heliora_healthcheck.sh --boot --auto-rollback >>/data/heliora_deploy/healthcheck.log 2>&1 &
fi
EOF
    cat
  } < "${launch}" > "${tmp}"
  cat "${tmp}" > "${launch}"
  rm -f "${tmp}"
  chmod +x "${launch}"
  heliora_log "installed health-check boot hook into ${launch}"
}

heliora_copy_deploy_scripts() {
  local src_dir="$1"
  local dest="${HELIORA_DEPLOY_DIR}"
  local f
  if heliora_is_dry_run; then
    heliora_log "DRY-RUN: copy installer scripts to ${dest}"
    return 0
  fi
  mkdir -p "${dest}"
  for f in heliora_common.sh heliora_install.sh heliora_rollback.sh heliora_healthcheck.sh heliora_healthcheck.py; do
    if [[ -f "${src_dir}/${f}" ]]; then
      cp -f "${src_dir}/${f}" "${dest}/${f}"
      chmod +x "${dest}/${f}" || true
    fi
  done
  heliora_log "copied Heliora scripts to ${dest}"
}

heliora_atomic_swap() {
  local live="$1"
  local staging="$2"
  local backup="$3"
  local backup_prev="$4"

  if heliora_is_dry_run; then
    heliora_log "DRY-RUN: atomic swap ${staging} -> ${live} (backup ${backup})"
    return 0
  fi

  [[ -d "${staging}" ]] || heliora_die "staging tree missing: ${staging}"

  if [[ -d "${backup}" ]]; then
    rm -rf "${backup_prev}"
    mv "${backup}" "${backup_prev}"
  fi

  if [[ -d "${live}" ]]; then
    mv "${live}" "${backup}"
  fi

  if ! mv "${staging}" "${live}"; then
    heliora_log "swap failed; attempting to restore ${backup} -> ${live}"
    if [[ -d "${backup}" && ! -d "${live}" ]]; then
      mv "${backup}" "${live}" || true
    fi
    heliora_die "atomic swap failed"
  fi

  # Keep the live tree bootable.
  if [[ ! -f "${live}/launch_openpilot.sh" ]]; then
    heliora_log "live tree looks broken after swap; restoring backup"
    rm -rf "${staging}"
    mv "${live}" "${staging}" || true
    if [[ -d "${backup}" ]]; then
      mv "${backup}" "${live}" || true
    fi
    heliora_die "swapped tree is missing launch_openpilot.sh"
  fi
  heliora_log "swap complete: ${live} is now the Heliora tree; backup at ${backup}"
}

heliora_reboot() {
  if [[ "${HELIORA_SKIP_REBOOT:-0}" == "1" ]] || heliora_is_dry_run; then
    heliora_log "skipping reboot (dry-run or HELIORA_SKIP_REBOOT=1)"
    return 0
  fi
  heliora_log "rebooting comma"
  if command -v sudo >/dev/null 2>&1; then
    sudo reboot
  else
    reboot
  fi
}
