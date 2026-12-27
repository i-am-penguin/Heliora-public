#!/usr/bin/env bash
# Off-device tests for the Heliora installer, rollback, and health-check scripts.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." >/dev/null && pwd)"
INSTALL_DIR="${ROOT}/scripts/install"
WORKDIR="$(mktemp -d)"
FAKE_REMOTE="${WORKDIR}/remote.git"
DATA_ROOT="${WORKDIR}/data"
PASS=0
FAIL=0

cleanup() {
  rm -rf "${WORKDIR}"
}
trap cleanup EXIT

pass() {
  PASS=$((PASS + 1))
  echo "PASS: $*"
}

fail() {
  FAIL=$((FAIL + 1))
  echo "FAIL: $*"
}

assert_file() {
  if [[ -f "$1" ]]; then
    pass "file exists: $1"
  else
    fail "missing file: $1"
  fi
}

assert_dir() {
  if [[ -d "$1" ]]; then
    pass "dir exists: $1"
  else
    fail "missing dir: $1"
  fi
}

assert_eq() {
  if [[ "$1" == "$2" ]]; then
    pass "$3"
  else
    fail "$3 (got '$1', expected '$2')"
  fi
}

make_prebuilt_tree() {
  local dest="$1"
  local src_commit="$2"
  mkdir -p "${dest}/openpilot/common" "${dest}/openpilot/system/camerad" "${dest}/openpilot/selfdrive/pandad"
  printf '#!/usr/bin/env bash\nexec ./launch_chffrplus.sh\n' > "${dest}/launch_openpilot.sh"
  printf '#!/usr/bin/env bash\necho launch\n' > "${dest}/launch_chffrplus.sh"
  chmod +x "${dest}/launch_openpilot.sh" "${dest}/launch_chffrplus.sh"
  : > "${dest}/prebuilt"
  printf '%s\n' "${src_commit}" > "${dest}/git_src_commit"
  # Fake ELF-like files; architecture checks are skipped in this test.
  printf 'fake\n' > "${dest}/openpilot/common/libparams_c.so"
  printf 'fake\n' > "${dest}/openpilot/system/camerad/camerad"
  printf 'fake\n' > "${dest}/openpilot/selfdrive/pandad/pandad"
}

echo "=== building fake remotes ==="
git init -q "${WORKDIR}/src"
make_prebuilt_tree "${WORKDIR}/src" "8f0cd5bff7300845e0e3176f3fb9e28f3e5abfb6"
git -C "${WORKDIR}/src" add -A
git -C "${WORKDIR}/src" -c user.email=test@heliora.local -c user.name=HelioraTest commit -q -m "fake rc"
git -C "${WORKDIR}/src" branch -M release-candidate
git clone -q --bare "${WORKDIR}/src" "${FAKE_REMOTE}"

# device branch with the known-good source commit
git -C "${WORKDIR}/src" checkout -q -b device
printf '%s\n' "8acf04083f23506c550aec6d19a8725c7c90a737" > "${WORKDIR}/src/git_src_commit"
git -C "${WORKDIR}/src" add git_src_commit
git -C "${WORKDIR}/src" -c user.email=test@heliora.local -c user.name=HelioraTest commit -q -m "fake device"
git -C "${WORKDIR}/src" push -q "${FAKE_REMOTE}" device

mkdir -p "${DATA_ROOT}/openpilot" "${DATA_ROOT}/params/d"
printf '#!/usr/bin/env bash\necho stock\n' > "${DATA_ROOT}/openpilot/launch_openpilot.sh"
printf 'stock\n' > "${DATA_ROOT}/openpilot/STOCK"

export HELIORA_DATA_ROOT="${DATA_ROOT}"
export HELIORA_ALLOW_NON_DEVICE=1
export HELIORA_SKIP_ARCH_CHECK=1
export HELIORA_SKIP_REBOOT=1
export HELIORA_REPO_URL="file://${FAKE_REMOTE}"
export HELIORA_MIN_FREE_MB=1

echo "=== dry-run ==="
if bash "${INSTALL_DIR}/heliora_install.sh" --dry-run --no-wait --repo "file://${FAKE_REMOTE}"; then
  pass "dry-run exited 0"
else
  fail "dry-run failed"
fi
assert_file "${DATA_ROOT}/heliora_deploy/id_ed25519.pub"
if grep -q stock "${DATA_ROOT}/openpilot/STOCK"; then
  pass "dry-run left the live tree unchanged"
else
  fail "dry-run modified the live tree"
fi

echo "=== install ==="
if bash "${INSTALL_DIR}/heliora_install.sh" --no-wait --no-reboot --repo "file://${FAKE_REMOTE}" --branch release-candidate; then
  pass "install exited 0"
else
  fail "install failed"
fi
assert_file "${DATA_ROOT}/openpilot/prebuilt"
assert_file "${DATA_ROOT}/openpilot.heliora.bak/STOCK"
assert_eq "$(tr -d '[:space:]' < "${DATA_ROOT}/openpilot/git_src_commit")" "8f0cd5bff7300845e0e3176f3fb9e28f3e5abfb6" "installed RC git_src_commit"
assert_eq "$(cat "${DATA_ROOT}/params/d/DisableUpdates")" "1" "DisableUpdates param"
assert_eq "$(cat "${DATA_ROOT}/params/d/HelioraUAE")" "1" "HelioraUAE param"
assert_file "${DATA_ROOT}/heliora_deploy/pending_healthcheck"
if grep -q HELIORA_HEALTHCHECK_HOOK "${DATA_ROOT}/openpilot/launch_chffrplus.sh"; then
  pass "boot hook installed"
else
  fail "boot hook missing"
fi

echo "=== rollback to backup ==="
if bash "${INSTALL_DIR}/heliora_rollback.sh" --no-reboot; then
  pass "rollback exited 0"
else
  fail "rollback failed"
fi
assert_file "${DATA_ROOT}/openpilot/STOCK"
if [[ ! -f "${DATA_ROOT}/heliora_deploy/pending_healthcheck" ]]; then
  pass "pending health check cleared after rollback"
else
  fail "pending health check still present after rollback"
fi

echo "=== reject bad git_src_commit ==="
git -C "${WORKDIR}/src" checkout -q release-candidate
printf '%s\n' "deadbeef" > "${WORKDIR}/src/git_src_commit"
git -C "${WORKDIR}/src" add git_src_commit
git -C "${WORKDIR}/src" -c user.email=test@heliora.local -c user.name=HelioraTest commit -q -m "bad commit"
git -C "${WORKDIR}/src" push -q "${FAKE_REMOTE}" release-candidate
if bash "${INSTALL_DIR}/heliora_install.sh" --no-wait --no-reboot --repo "file://${FAKE_REMOTE}" --branch release-candidate; then
  fail "install accepted a mismatched git_src_commit"
else
  pass "install rejected a mismatched git_src_commit"
fi
assert_file "${DATA_ROOT}/openpilot/STOCK"

echo
echo "Results: ${PASS} passed, ${FAIL} failed"
if (( FAIL > 0 )); then
  exit 1
fi
