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
HELIORA_FAILED_DIR="${HELIORA_FAILED_DIR:-${HELIORA_DATA_ROOT}/openpilot.heliora.failed}"
HELIORA_PARAMS_DIR="${HELIORA_PARAMS_DIR:-${HELIORA_DATA_ROOT}/params/d}"
HELIORA_KEY_PATH="${HELIORA_KEY_PATH:-${HELIORA_DEPLOY_DIR}/id_ed25519}"
HELIORA_KNOWN_HOSTS="${HELIORA_KNOWN_HOSTS:-${HELIORA_DEPLOY_DIR}/known_hosts}"
HELIORA_LOG_FILE="${HELIORA_LOG_FILE:-${HELIORA_DEPLOY_DIR}/install.log}"
HELIORA_STATE_FILE="${HELIORA_STATE_FILE:-${HELIORA_DEPLOY_DIR}/state}"
HELIORA_PENDING_HEALTHCHECK="${HELIORA_PENDING_HEALTHCHECK:-${HELIORA_DEPLOY_DIR}/pending_healthcheck}"
HELIORA_ROLLBACK_COUNT_FILE="${HELIORA_ROLLBACK_COUNT_FILE:-${HELIORA_DEPLOY_DIR}/rollback_count}"
HELIORA_HEALTH_LOG="${HELIORA_HEALTH_LOG:-${HELIORA_DEPLOY_DIR}/healthcheck.log}"

HELIORA_REPO_URL="${HELIORA_REPO_URL:-https://github.com/i-am-penguin/Heliora-public.git}"
HELIORA_DEFAULT_BRANCH="${HELIORA_DEFAULT_BRANCH:-heliora/v6-release}"
HELIORA_FALLBACK_BRANCH="${HELIORA_FALLBACK_BRANCH:-device}"
HELIORA_MIN_FREE_MB="${HELIORA_MIN_FREE_MB:-3072}"
HELIORA_WAIT_TIMEOUT_S="${HELIORA_WAIT_TIMEOUT_S:-1800}"
HELIORA_WAIT_INTERVAL_S="${HELIORA_WAIT_INTERVAL_S:-10}"

# Known-good source commit of the fallback branch.
HELIORA_DEVICE_SRC_COMMIT="8acf04083f23506c550aec6d19a8725c7c90a737"

# Over SSH, PATH does not have the venv that openpilot runs in.
HELIORA_VENV_PYTHON="${HELIORA_VENV_PYTHON:-/usr/local/venv/bin/python3}"

HELIORA_SCRIPTS=(
  heliora_common.sh
  heliora_install.sh
  heliora_rollback.sh
  heliora_healthcheck.sh
  heliora_healthcheck.py
  heliora_lfs_fetch.py
  heliora_verify_release.py
)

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

# Seconds since boot. The comma's clock is months off at boot and jumps once it has a network, so never time with date.
heliora_uptime_s() {
  local up
  read -r up _ < /proc/uptime
  printf '%s\n' "${up%%.*}"
}

heliora_python() {
  if [[ -x "${HELIORA_VENV_PYTHON}" ]]; then
    "${HELIORA_VENV_PYTHON}" "$@"
  else
    python3 "$@"
  fi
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

# AGNOS does not have the file command, so read the ELF header: magic, 64-bit, and machine 0xb7 (aarch64).
heliora_is_aarch64_elf() {
  local header
  header="$(od -An -v -tx1 -N20 "$1" 2>/dev/null | tr -d ' \n')" || return 1
  [[ "${header}" == 7f454c4602* && "${header:36:4}" == "b700" ]]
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
      heliora_die "architecture check failed for ${sample}: not an aarch64 binary"
    fi
    heliora_log "aarch64 OK: ${sample}"
  done
  if (( missing == 1 )); then
    heliora_die "one or more required aarch64 binaries are missing from ${tree}"
  fi

  # The fallback branch is comma's own release and does not have this check
  local verify="${tree}/scripts/install/heliora_verify_release.py"
  if [[ -f "${verify}" ]]; then
    heliora_log "checking that this release runs on this comma (takes a minute)"
    heliora_python "${verify}" --device "${tree}" || heliora_die "this release does not run on this comma; nothing was changed"
  fi
}

# launch_env.sh accepts a rebuild of its AGNOS version, like 20.8-sunnypilot.1. The fallback branch is older and would
# reflash the comma in a loop, so tell it the version that is installed.
heliora_accept_agnos_rebuild() {
  local tree="$1"
  local installed wanted
  installed="$(cat "${HELIORA_AGNOS_VERSION_FILE:-/VERSION}" 2>/dev/null || true)"
  wanted="$(sed -n 's/^ *export AGNOS_VERSION="\(.*\)"$/\1/p' "${tree}/launch_env.sh" 2>/dev/null || true)"
  if [[ -n "${wanted}" && "${installed}" == "${wanted}"-* ]] && ! grep -q '/VERSION' "${tree}/launch_env.sh"; then
    sed -i "s/^\( *export AGNOS_VERSION=\)\"${wanted}\"$/\1\"${installed}\"/" "${tree}/launch_env.sh"
    heliora_log "AGNOS ${installed} is a rebuild of ${wanted}; it will not be reflashed"
  fi
}

# A release leaves out the 41 MB program that shows the progress of an AGNOS update. If this comma needs one, take it from
# the installed tree. Without it the update still runs, but the screen stays on the logo.
heliora_keep_agnos_updater() {
  local tree="$1"
  local updater="openpilot/common/hardware/comma/updater"
  local installed wanted
  installed="$(cat "${HELIORA_AGNOS_VERSION_FILE:-/VERSION}" 2>/dev/null || true)"
  wanted="$(sed -n 's/^ *export AGNOS_VERSION="\(.*\)"$/\1/p' "${tree}/launch_env.sh" 2>/dev/null || true)"
  if [[ -z "${installed}" || -z "${wanted}" || "${installed}" == "${wanted}" || "${installed}" == "${wanted}"-* || -e "${tree}/${updater}" ]]; then
    return 0
  fi
  heliora_log "AGNOS ${installed} will be updated to ${wanted} after the reboot. Keep the comma powered; it can take 10 minutes"
  if [[ -x "${HELIORA_OPENPILOT_DIR}/${updater}" ]]; then
    mkdir -p "${tree}/$(dirname "${updater}")"
    cp "${HELIORA_OPENPILOT_DIR}/${updater}" "${tree}/${updater}"
  else
    heliora_log "the screen will only show the logo meanwhile"
  fi
}

# Everything the comma needs is in git. This is for a file that was added to Git LFS by mistake.
heliora_fetch_lfs() {
  local tree="$1"
  local fetch="${tree}/scripts/install/heliora_lfs_fetch.py"
  if [[ ! -f "${fetch}" ]]; then
    return 0
  fi
  heliora_python "${fetch}" "${tree}" || heliora_die "some files could not be downloaded; nothing was changed. Check the network and run the installer again"
}

# The detectors only run on the comma once they are compiled for its GPU. Driving does not need them, so this never stops
# an installation: launch_chffrplus.sh tries again after each start.
heliora_compile_models() {
  local tree="$1"
  local compile="${tree}/scripts/install/heliora_compile_models.py"
  if [[ ! -f "${compile}" ]]; then
    return 0
  fi
  heliora_log "preparing the detectors for this comma (can take a few minutes)"
  heliora_python "${compile}" "${tree}" || heliora_log "NOTE: some detectors are not ready. The comma tries again by itself when the car is off"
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
  for f in "${HELIORA_SCRIPTS[@]}"; do
    # -ef: the installer often runs from the deploy directory itself
    if [[ -f "${src_dir}/${f}" && ! "${src_dir}/${f}" -ef "${dest}/${f}" ]]; then
      # rename into place, since bash may still be reading the old file
      cp -f "${src_dir}/${f}" "${dest}/.${f}.new"
      chmod +x "${dest}/.${f}.new"
      mv -f "${dest}/.${f}.new" "${dest}/${f}"
    fi
  done
  heliora_log "copied Heliora scripts to ${dest}"
}

# A Heliora install (it has the boot hook) that has not passed its health check
heliora_is_unproven() {
  grep -q HELIORA_HEALTHCHECK_HOOK "$1/launch_chffrplus.sh" 2>/dev/null &&
    [[ "$(cat "${HELIORA_STATE_FILE}" 2>/dev/null)" != "healthy" ]]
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

  if [[ -d "${live}" && -d "${backup}" ]] && heliora_is_unproven "${live}"; then
    # Keep the backup that works. A rollback must not bring back an install that never passed its health check.
    heliora_log "the current software never passed its health check; keeping the backup at ${backup}"
    rm -rf "${HELIORA_FAILED_DIR}"
    mv "${live}" "${HELIORA_FAILED_DIR}"
  else
    if [[ -d "${backup}" ]]; then
      rm -rf "${backup_prev}"
      mv "${backup}" "${backup_prev}"
    fi
    if [[ -d "${live}" ]]; then
      mv "${live}" "${backup}"
    fi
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
