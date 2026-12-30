#!/usr/bin/env bash
# One-command Heliora installer for the comma four. Run over SSH as the comma user:
#   curl -fsSL https://raw.githubusercontent.com/i-am-penguin/Heliora-public/heliora/v6-release/scripts/install/heliora_install.sh | bash
# To install another branch, or see the options:
#   curl -fsSL <the same URL> | bash -s -- --branch NAME
#   curl -fsSL <the same URL> | bash -s -- --help
set -euo pipefail

# From a pipe there is no script directory: download all the scripts from the branch, then run them from there.
if [[ -z "${BASH_SOURCE[0]:-}" ]]; then
  deploy="${HELIORA_DEPLOY_DIR:-${HELIORA_DATA_ROOT:-/data}/heliora_deploy}"
  branch="${HELIORA_DEFAULT_BRANCH:-heliora/v6-release}"
  args=("$@")
  for ((i = 0; i + 1 < ${#args[@]}; i++)); do
    if [[ "${args[i]}" == "--branch" ]]; then
      branch="${args[i + 1]}"
    fi
  done
  raw="${HELIORA_RAW_URL:-https://raw.githubusercontent.com/i-am-penguin/Heliora-public}/${branch}/scripts/install"
  new="$(mktemp -d)"
  for f in heliora_common.sh heliora_install.sh heliora_rollback.sh heliora_healthcheck.sh heliora_healthcheck.py heliora_lfs_fetch.py heliora_verify_release.py; do
    curl -fsSL --retry 3 "${raw}/${f}" -o "${new}/${f}" || { echo "ERROR: could not download ${raw}/${f}; nothing was changed" >&2; exit 1; }
  done
  mkdir -p "${deploy}"
  mv -f "${new}"/heliora_* "${deploy}/"
  rm -rf "${new}"
  chmod +x "${deploy}"/heliora_*
  exec bash "${deploy}/heliora_install.sh" "$@" < /dev/null
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" >/dev/null && pwd)"
# shellcheck source=heliora_common.sh
source "${SCRIPT_DIR}/heliora_common.sh"

BRANCH="${HELIORA_DEFAULT_BRANCH}"
WAIT_FOR_ACCESS=1
DO_REBOOT=1
PRINT_KEY_ONLY=0
ACCEPT_TERMS=0

usage() {
  cat << 'EOF'
Heliora installer for comma four

Usage:
  heliora_install.sh [options]

Options:
  --branch NAME         Branch to install (default: heliora/v6-release)
  --repo URL            Git remote (default: the public Heliora repository). An SSH
                        URL makes a deploy key and waits until GitHub accepts it
  --accept-terms        Accept openpilot's terms and skip its training guide, if the screen still asks for them.
                        You must have read https://comma.ai/terms and know how to supervise openpilot
  --dry-run             Print actions; do not clone, swap, or reboot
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
    --accept-terms)
      ACCEPT_TERMS=1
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
heliora_need_cmd df
heliora_need_cmd awk
heliora_need_cmd od
heliora_require_device_or_override
heliora_ensure_deploy_dir

heliora_log "Heliora installer starting (branch=${BRANCH}, dry_run=${HELIORA_DRY_RUN:-0})"
heliora_log "repo=${HELIORA_REPO_URL}"
heliora_log "data root=${HELIORA_DATA_ROOT}"

uses_ssh() {
  [[ "${HELIORA_REPO_URL}" == git@* || "${HELIORA_REPO_URL}" == ssh://* ]]
}

ensure_deploy_key() {
  heliora_need_cmd ssh-keygen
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
  deadline=$(( $(heliora_uptime_s) + HELIORA_WAIT_TIMEOUT_S ))
  while true; do
    if [[ "$(git ls-remote --heads "${HELIORA_REPO_URL}" "refs/heads/${BRANCH}" 2>/dev/null || true)" == *"refs/heads/${BRANCH}"* ]]; then
      heliora_log "GitHub access confirmed for branch ${BRANCH}"
      return 0
    fi
    now="$(heliora_uptime_s)"
    if (( now >= deadline )); then
      heliora_die "could not reach branch ${BRANCH} of ${HELIORA_REPO_URL} within ${HELIORA_WAIT_TIMEOUT_S}s"
    fi
    heliora_log "no access yet (check the network, and the deploy key for a private repository). Retrying in ${HELIORA_WAIT_INTERVAL_S}s..."
    sleep "${HELIORA_WAIT_INTERVAL_S}"
  done
}

# An update only needs the files that changed. Take the rest from a tree of this repository that is already here:
# the server leaves out what the installed commit has. The files are hard links, so the old tree is not touched.
clone_from_installed() {
  local tree url head
  for tree in "${HELIORA_OPENPILOT_DIR}" "${HELIORA_BACKUP_DIR}"; do
    url="$(git -C "${tree}" config --get remote.origin.url 2>/dev/null || true)"
    if [[ "${url,,}" != "${HELIORA_REPO_URL,,}" || ! -d "${tree}/.git/objects" ]]; then
      continue
    fi
    heliora_log "reusing the files of ${tree}"
    if head="$(git -C "${tree}" rev-parse --verify 'HEAD^{commit}')" &&
       git init -q "${HELIORA_STAGING_DIR}" &&
       rm -rf "${HELIORA_STAGING_DIR}/.git/objects" &&
       cp -al "${tree}/.git/objects" "${HELIORA_STAGING_DIR}/.git/objects" &&
       { [[ ! -f "${tree}/.git/shallow" ]] || cp "${tree}/.git/shallow" "${HELIORA_STAGING_DIR}/.git/shallow"; } &&
       git -C "${HELIORA_STAGING_DIR}" update-ref refs/heliora/installed "${head}" &&
       git -C "${HELIORA_STAGING_DIR}" remote add -t "${BRANCH}" origin "${HELIORA_REPO_URL}" &&
       git -C "${HELIORA_STAGING_DIR}" fetch --no-tags --depth 1 origin "+refs/heads/${BRANCH}:refs/remotes/origin/${BRANCH}" &&
       GIT_LFS_SKIP_SMUDGE=1 git -C "${HELIORA_STAGING_DIR}" checkout -q -B "${BRANCH}" "refs/remotes/origin/${BRANCH}" &&
       git -C "${HELIORA_STAGING_DIR}" update-ref -d refs/heliora/installed &&
       git -C "${HELIORA_STAGING_DIR}" repack -adq --window=0; then  # drops what only the old version had
      return 0
    fi
    heliora_log "that did not work; downloading everything"
    rm -rf "${HELIORA_STAGING_DIR}"
    return 1
  done
  return 1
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
  if clone_from_installed; then
    return 0
  fi
  # AGNOS may have Git LFS without credentials for this repository; every file the comma needs is in git
  GIT_LFS_SKIP_SMUDGE=1 git clone --branch "${BRANCH}" --single-branch --depth 1 "${HELIORA_REPO_URL}" "${HELIORA_STAGING_DIR}"
}

set_heliora_params() {
  # Keep the stock updater from replacing this private fork.
  heliora_put_param "DisableUpdates" "1"
  heliora_put_param "IsMetric" "1"
  heliora_put_param "HelioraUAE" "1"
  heliora_put_param "CameraOffset" "0.0"
  heliora_put_param "HelioraUAESpeedLimitOffsetKph" "0"
  # Every option that is off by default starts off. An earlier install may have saved it as on, when that was its default.
  # The Tesla account options stay, since they only work after the owner has set them up.
  local key
  while read -r key; do
    heliora_put_param "${key}" "0"
  done < <(sed -nE 's/^ *\{"(Heliora[A-Za-z0-9]+)", \{PERSISTENT, BOOL, "0"\}\}.*/\1/p' "${HELIORA_OPENPILOT_DIR}/openpilot/common/params_keys.h" 2>/dev/null | grep -v '^HelioraTesla')
  heliora_put_param "SshEnabled" "1"
}

# openpilot does not start driving until these are done. sunnypilot and openpilot use the same params, so usually they are.
check_terms() {
  local versions terms training
  versions="${HELIORA_OPENPILOT_DIR}/openpilot/common/version.py"
  terms="$(sed -n 's/^terms_version.*"\(.*\)"$/\1/p' "${versions}" 2>/dev/null || true)"
  training="$(sed -n 's/^training_version.*"\(.*\)"$/\1/p' "${versions}" 2>/dev/null || true)"
  if [[ -z "${terms}" || -z "${training}" ]]; then
    return 0
  fi
  if (( ACCEPT_TERMS == 1 )); then
    heliora_put_param "HasAcceptedTerms" "${terms}"
    heliora_put_param "CompletedTrainingVersion" "${training}"
  elif [[ "$(cat "${HELIORA_PARAMS_DIR}/HasAcceptedTerms" 2>/dev/null)" != "${terms}" ||
          "$(cat "${HELIORA_PARAMS_DIR}/CompletedTrainingVersion" 2>/dev/null)" != "${training}" ]]; then
    heliora_log "NOTE: after the reboot, accept the terms and finish the training guide on the comma's screen. It stays offroad until then."
  fi
}

if uses_ssh || (( PRINT_KEY_ONLY == 1 )); then
  ensure_deploy_key
  print_deploy_key
fi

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
heliora_fetch_lfs "${HELIORA_STAGING_DIR}"
heliora_verify_prebuilt "${HELIORA_STAGING_DIR}" "${BRANCH}"
if [[ -f "${HELIORA_STAGING_DIR}/scripts/install/heliora_common.sh" ]]; then
  heliora_copy_deploy_scripts "${HELIORA_STAGING_DIR}/scripts/install"
else
  heliora_copy_deploy_scripts "${SCRIPT_DIR}"
fi
heliora_accept_agnos_rebuild "${HELIORA_STAGING_DIR}"
heliora_keep_agnos_updater "${HELIORA_STAGING_DIR}"
heliora_compile_models "${HELIORA_STAGING_DIR}"
heliora_install_boot_hook "${HELIORA_STAGING_DIR}"
heliora_atomic_swap "${HELIORA_OPENPILOT_DIR}" "${HELIORA_STAGING_DIR}" "${HELIORA_BACKUP_DIR}" "${HELIORA_BACKUP_PREV_DIR}"
set_heliora_params
check_terms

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
