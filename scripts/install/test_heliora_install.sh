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
  # shellcheck disable=SC2016
  printf 'if [ -z "$AGNOS_VERSION" ]; then\n  export AGNOS_VERSION="20.8"\nfi\n' > "${dest}/launch_env.sh"
  : > "${dest}/prebuilt"
  printf '%s\n' "${src_commit}" > "${dest}/git_src_commit"
  # Fake ELF-like files; architecture checks are skipped in this test.
  cp "${ROOT}/openpilot/common/params_keys.h" "${dest}/openpilot/common/params_keys.h"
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
printf 1 > "${DATA_ROOT}/params/d/HelioraVisionLights"  # saved by an earlier install, where it was on by default
printf 1 > "${DATA_ROOT}/params/d/HelioraTeslaNav"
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
if [[ -e "${DATA_ROOT}/heliora_deploy/id_ed25519" ]]; then
  fail "a public repository does not need a deploy key"
else
  pass "no deploy key for a public repository"
fi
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
for key in HelioraVisionLights HelioraLateralBuffer HelioraLongitudinalSafety HelioraUAESpeedLimitControl HelioraSpeedBumps; do
  assert_eq "$(cat "${DATA_ROOT}/params/d/${key}")" "0" "${key} starts off"
done
assert_eq "$(cat "${DATA_ROOT}/params/d/HelioraTeslaNav")" "1" "the owner's Tesla account options stay"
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
git -C "${WORKDIR}/src" checkout -q -b bad device
printf '%s\n' "deadbeef" > "${WORKDIR}/src/git_src_commit"
git -C "${WORKDIR}/src" add git_src_commit
git -C "${WORKDIR}/src" -c user.email=test@heliora.local -c user.name=HelioraTest commit -q -m "bad commit"
git -C "${WORKDIR}/src" push -q "${FAKE_REMOTE}" bad:device
if bash "${INSTALL_DIR}/heliora_install.sh" --no-wait --no-reboot --repo "file://${FAKE_REMOTE}" --branch device; then
  fail "install accepted a mismatched git_src_commit"
else
  pass "install rejected a mismatched git_src_commit"
fi
assert_file "${DATA_ROOT}/openpilot/STOCK"

git -C "${WORKDIR}/src" push -q -f "${FAKE_REMOTE}" device

echo "=== run from the deploy directory ==="
printf '20.8-sunnypilot.1' > "${WORKDIR}/installed_version"
export HELIORA_AGNOS_VERSION_FILE="${WORKDIR}/installed_version"
if bash "${DATA_ROOT}/heliora_deploy/heliora_install.sh" --no-wait --no-reboot --branch device; then
  pass "install from the deploy directory exited 0"
else
  fail "install from the deploy directory failed"
fi
assert_file "${DATA_ROOT}/openpilot/prebuilt"
assert_file "${DATA_ROOT}/openpilot.heliora.bak/STOCK"

echo "=== installing over an install that never passed its health check keeps the working backup ==="
if bash "${DATA_ROOT}/heliora_deploy/heliora_install.sh" --no-wait --no-reboot --branch device; then
  pass "second install exited 0"
else
  fail "second install failed"
fi
assert_file "${DATA_ROOT}/openpilot.heliora.bak/STOCK"

echo "=== one command, piped into bash ==="
mkdir -p "${WORKDIR}/raw/device/scripts"
cp -R "${INSTALL_DIR}" "${WORKDIR}/raw/device/scripts/install"
if HELIORA_DATA_ROOT="${WORKDIR}/data2" HELIORA_RAW_URL="file://${WORKDIR}/raw" \
   bash -s -- --no-wait --no-reboot --branch device < "${INSTALL_DIR}/heliora_install.sh"; then
  pass "piped install exited 0"
else
  fail "piped install failed"
fi
assert_file "${WORKDIR}/data2/openpilot/prebuilt"
assert_file "${WORKDIR}/data2/heliora_deploy/heliora_verify_release.py"

echo "=== architecture check without the file command ==="
if grep -nE '(^|[^_[:alnum:]])file -b|need_cmd file' "${INSTALL_DIR}"/heliora_*.sh; then
  fail "a script needs the file command, which AGNOS does not have"
else
  pass "no script needs the file command"
fi
# shellcheck source=heliora_common.sh
source "${INSTALL_DIR}/heliora_common.sh"
set +e
elf_header() { printf '\x7fELF\x02\x01\x01\0\0\0\0\0\0\0\0\0\x03\0%b' "$1"; }
elf_header '\xb7\0' > "${WORKDIR}/arm"
elf_header '\x3e\0' > "${WORKDIR}/x86"
heliora_is_aarch64_elf "${WORKDIR}/arm"; assert_eq "$?" "0" "aarch64 binary accepted"
heliora_is_aarch64_elf "${WORKDIR}/x86"; assert_eq "$?" "1" "x86 binary refused"
heliora_is_aarch64_elf "${INSTALL_DIR}/heliora_install.sh"; assert_eq "$?" "1" "script refused"
heliora_is_aarch64_elf "${WORKDIR}/missing"; assert_eq "$?" "1" "missing file refused"

echo "=== a clock jump at boot does not end the wait for manager ==="
mkdir -p "${WORKDIR}/bin"
cat > "${WORKDIR}/bin/date" << 'EOF'
#!/usr/bin/env bash
# every call is a month later
n="$(cat "${CLOCK}" 2>/dev/null || echo 1)"
echo "$((n + 1))" > "${CLOCK}"
if [[ "$1" == "+%s" ]]; then echo "$((n * 2600000))"; else echo "2026-10-15T00:00:00Z"; fi
EOF
cat > "${WORKDIR}/bin/pgrep" << 'EOF'
#!/usr/bin/env bash
# manager.py starts on the third look
n="$(cat "${LOOKS}" 2>/dev/null || echo 1)"
echo "$((n + 1))" > "${LOOKS}"
(( n >= 3 ))
EOF
chmod +x "${WORKDIR}/bin/date" "${WORKDIR}/bin/pgrep"
log="$(CLOCK="${WORKDIR}/clock" LOOKS="${WORKDIR}/looks" HELIORA_FORCE_HEALTHCHECK=1 PATH="${WORKDIR}/bin:${PATH}" \
  bash "${INSTALL_DIR}/heliora_healthcheck.sh" --boot --dry-run --wait 60 --timeout 1 2>&1)"
if [[ "${log}" == *"manager.py is running"* ]]; then
  pass "waited for manager through the clock jump"
else
  fail "gave up on manager: ${log}"
fi

echo "=== AGNOS version ==="
agnos_version_for() {
  printf '%s' "$1" > "${WORKDIR}/VERSION"
  sed "s#/VERSION#${WORKDIR}/VERSION#g" "${ROOT}/launch_env.sh" > "${WORKDIR}/launch_env.sh"
  # shellcheck disable=SC2016
  env -u AGNOS_VERSION bash -c 'source "$1"; echo "$AGNOS_VERSION"' _ "${WORKDIR}/launch_env.sh"
}
assert_eq "$(agnos_version_for 20.8)" "20.8" "20.8 needs no update"
assert_eq "$(agnos_version_for 20.8-sunnypilot.1)" "20.8-sunnypilot.1" "20.8-sunnypilot.1 needs no update"
assert_eq "$(agnos_version_for 20.80)" "20.8" "20.80 is another version"
assert_eq "$(agnos_version_for 19.1-sunnypilot.1)" "20.8" "19.1-sunnypilot.1 is another version"

# shellcheck disable=SC2016
assert_eq "$(cd "${DATA_ROOT}/openpilot" && env -u AGNOS_VERSION bash -c 'source ./launch_env.sh; echo "$AGNOS_VERSION"')" "20.8-sunnypilot.1" "the fallback branch does not reflash a rebuilt AGNOS"

echo "=== update downloads only what changed ==="
git -C "${WORKDIR}/src" checkout -q release-candidate
head -c 3000000 /dev/urandom > "${WORKDIR}/src/model.safetensors"
printf '%s\n' "1111111111111111111111111111111111111111" > "${WORKDIR}/src/git_src_commit"
git -C "${WORKDIR}/src" add -A
git -C "${WORKDIR}/src" -c user.email=test@heliora.local -c user.name=HelioraTest commit -q -m "v1"
git -C "${WORKDIR}/src" push -q "${FAKE_REMOTE}" release-candidate
update() {
  bash "${INSTALL_DIR}/heliora_install.sh" --no-wait --no-reboot --repo "file://${FAKE_REMOTE}" --branch release-candidate 2>&1
}
update > "${WORKDIR}/v1.log" || fail "first install failed"
old_size="$(du -s "${DATA_ROOT}/openpilot/.git" | cut -f1)"
printf '%s\n' "2222222222222222222222222222222222222222" > "${WORKDIR}/src/git_src_commit"
printf 'export AGNOS_VERSION="21"\n' > "${WORKDIR}/src/launch_env.sh"
git -C "${WORKDIR}/src" add -A
git -C "${WORKDIR}/src" -c user.email=test@heliora.local -c user.name=HelioraTest commit -q -m "v2"
git -C "${WORKDIR}/src" push -q "${FAKE_REMOTE}" release-candidate
printf 'healthy\n' > "${DATA_ROOT}/heliora_deploy/state"  # so that this version becomes the backup
mkdir -p "${DATA_ROOT}/openpilot/openpilot/common/hardware/comma"
printf 'updater' > "${DATA_ROOT}/openpilot/openpilot/common/hardware/comma/updater"
chmod +x "${DATA_ROOT}/openpilot/openpilot/common/hardware/comma/updater"
printf '20.8' > "${WORKDIR}/VERSION"
if HELIORA_AGNOS_VERSION_FILE="${WORKDIR}/VERSION" update > "${WORKDIR}/v2.log"; then
  pass "update exited 0"
else
  fail "update failed: $(cat "${WORKDIR}/v2.log")"
fi
if grep -q "reusing the files" "${WORKDIR}/v2.log" && ! grep -q "downloading everything" "${WORKDIR}/v2.log"; then
  pass "update reused the installed files"
else
  fail "update downloaded everything"
fi
assert_eq "$(cat "${DATA_ROOT}/openpilot/git_src_commit")" "2222222222222222222222222222222222222222" "updated to the new version"
assert_eq "$(git -C "${DATA_ROOT}/openpilot" rev-parse HEAD)" "$(git -C "${WORKDIR}/src" rev-parse HEAD)" "updated to the branch's commit"
if git -C "${DATA_ROOT}/openpilot" fsck --connectivity-only >/dev/null 2>&1 && git -C "${DATA_ROOT}/openpilot.heliora.bak" fsck >/dev/null 2>&1; then
  pass "both trees are complete"
else
  fail "a tree misses git objects"
fi
new_size="$(du -s "${DATA_ROOT}/openpilot/.git" | cut -f1)"
if (( new_size < old_size + 500 )); then
  pass "the update did not keep the old version"
else
  fail "the git folder grew from ${old_size} to ${new_size} KiB"
fi
assert_file "${DATA_ROOT}/openpilot/openpilot/common/hardware/comma/updater"

echo "=== a damaged installation is downloaded again ==="
find "${DATA_ROOT}/openpilot/.git/objects" -name '*.pack' -delete
if update > "${WORKDIR}/v3.log" && git -C "${DATA_ROOT}/openpilot" fsck >/dev/null 2>&1; then
  pass "recovered from a damaged git folder"
else
  fail "did not recover: $(tail -5 "${WORKDIR}/v3.log")"
fi

echo
echo "Results: ${PASS} passed, ${FAIL} failed"
if (( FAIL > 0 )); then
  exit 1
fi
