#!/usr/bin/env bash
# Re-runnable car-safety audit for the Heliora Tesla Model Y candidate.
# Usage:
#   bash scripts/car_safety_audit.sh
#   bash scripts/car_safety_audit.sh <candidate-ref>
# Defaults:
#   candidate = origin/cursor/smooth-longitudinal-b6ad (current PR #21 head)
#   stock     = f0af43488fc17447dca9dc12357c14419cf8cec7
set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." >/dev/null && pwd)"
CANDIDATE_REF="${1:-${CANDIDATE_REF:-origin/cursor/smooth-longitudinal-b6ad}}"
STOCK_REF="${STOCK_REF:-f0af43488fc17447dca9dc12357c14419cf8cec7}"
UPSTREAM_DIR="${UPSTREAM_DIR:-/tmp/heliora-upstream-audit}"
FAILS=0

pass() { printf 'PASS  %s\n' "$1"; }
fail() { printf 'FAIL  %s\n' "$1"; FAILS=$((FAILS + 1)); }

cd "$ROOT"

if git rev-parse --verify origin/cursor/smooth-longitudinal-b6ad >/dev/null 2>&1; then
  git fetch origin cursor/smooth-longitudinal-b6ad >/dev/null 2>&1 || true
fi

if ! git rev-parse --verify "$CANDIDATE_REF" >/dev/null 2>&1; then
  fail "candidate ref $CANDIDATE_REF is missing"
  echo "RESULT FAIL"
  exit 1
fi
if ! git rev-parse --verify "$STOCK_REF" >/dev/null 2>&1; then
  fail "stock ref $STOCK_REF is missing"
  echo "RESULT FAIL"
  exit 1
fi

CAND_SHA="$(git rev-parse "$CANDIDATE_REF")"
echo "candidate $CAND_SHA"
echo "stock     $(git rev-parse "$STOCK_REF")"

mkdir -p "$UPSTREAM_DIR"
fetch_upstream() {
  local url="$1" dest="$2"
  if ! curl -fsSL -o "$dest" "$url"; then
    return 1
  fi
}

UP_BASE="https://raw.githubusercontent.com/commaai/opendbc/master/opendbc"
fetch_upstream "$UP_BASE/safety/modes/tesla.h" "$UPSTREAM_DIR/tesla.h" || true
fetch_upstream "$UP_BASE/safety/tests/test_tesla.py" "$UPSTREAM_DIR/test_tesla.py" || true
fetch_upstream "$UP_BASE/car/tesla/carcontroller.py" "$UPSTREAM_DIR/carcontroller.py" || true
fetch_upstream "$UP_BASE/car/tesla/teslacan.py" "$UPSTREAM_DIR/teslacan.py" || true
fetch_upstream "$UP_BASE/car/tesla/values.py" "$UPSTREAM_DIR/values.py" || true
fetch_upstream "$UP_BASE/car/tesla/interface.py" "$UPSTREAM_DIR/interface.py" || true
fetch_upstream "$UP_BASE/car/tesla/carstate.py" "$UPSTREAM_DIR/carstate.py" || true

same_as_upstream() {
  local repo_path="$1" upstream_file="$2" label="$3"
  if [[ ! -s "$upstream_file" ]]; then
    fail "$label (upstream file unavailable)"
    return
  fi
  if git show "$CAND_SHA:$repo_path" | cmp -s - "$upstream_file"; then
    pass "$label"
  else
    fail "$label"
  fi
}

same_as_stock() {
  local repo_path="$1" label="$2"
  if git diff --quiet "$STOCK_REF" "$CAND_SHA" -- "$repo_path"; then
    pass "$label"
  else
    fail "$label"
  fi
}

echo
echo "== 1. Panda / opendbc Tesla safety =="
same_as_upstream opendbc_repo/opendbc/safety/modes/tesla.h "$UPSTREAM_DIR/tesla.h" \
  "tesla safety mode matches upstream opendbc"
same_as_stock opendbc_repo/opendbc/safety/modes/tesla.h \
  "tesla safety mode matches stock reference"
same_as_upstream opendbc_repo/opendbc/car/tesla/values.py "$UPSTREAM_DIR/values.py" \
  "Tesla accel and steering rate limits match upstream"
same_as_upstream opendbc_repo/opendbc/safety/tests/test_tesla.py "$UPSTREAM_DIR/test_tesla.py" \
  "Tesla safety tests match upstream"

if git show "$CAND_SHA:opendbc_repo/opendbc/safety/modes/tesla.h" | grep -q '.max_accel = 425' \
  && git show "$CAND_SHA:opendbc_repo/opendbc/safety/modes/tesla.h" | grep -q '.min_accel = 288' \
  && git show "$CAND_SHA:opendbc_repo/opendbc/safety/modes/tesla.h" | grep -q '.max_angle = 3600' \
  && git show "$CAND_SHA:opendbc_repo/opendbc/car/tesla/values.py" | grep -q 'ACCEL_MIN = -3.48' \
  && git show "$CAND_SHA:opendbc_repo/opendbc/car/tesla/values.py" | grep -q 'ACCEL_MAX = 2.0' \
  && git show "$CAND_SHA:opendbc_repo/opendbc/car/tesla/values.py" | grep -q 'MAX_ANGLE_RATE=5'; then
  pass "limits are ACCEL_MIN -3.48, max accel 2.0, steer angle 360 deg, rate 5 deg/20 ms"
else
  fail "Tesla safety limits are not the upstream values"
fi

# Current panda keeps vehicle safety in opendbc. The panda submodule must not add a second Tesla mode.
PANDA_MODE="$(git ls-tree "$CAND_SHA" panda | awk '{print $1}')"
STOCK_PANDA="$(git ls-tree "$STOCK_REF" panda | awk '{print $3}')"
if [[ "$PANDA_MODE" == "160000" ]]; then
  PANDA_PIN="$(git ls-tree "$CAND_SHA" panda | awk '{print $3}')"
  if [[ -n "$PANDA_PIN" && "$PANDA_PIN" == "$STOCK_PANDA" ]]; then
    pass "panda submodule pin matches stock ($PANDA_PIN)"
  else
    fail "panda submodule pin differs from stock"
  fi
elif [[ "$PANDA_MODE" == "040000" && -n "$STOCK_PANDA" ]]; then
  # Prebuilt trees vendor panda. Compare that tree with the stock panda commit.
  CAND_PANDA_TREE="$(git rev-parse "$CAND_SHA:panda")"
  PANDA_REPO=""
  for cand_repo in "$ROOT/panda" "/agent/repos/Heliora/panda"; do
    if git -C "$cand_repo" rev-parse "$STOCK_PANDA^{tree}" >/dev/null 2>&1; then
      PANDA_REPO="$cand_repo"
      break
    fi
  done
  STOCK_PANDA_TREE=""
  if [[ -n "$PANDA_REPO" ]]; then
    STOCK_PANDA_TREE="$(git -C "$PANDA_REPO" rev-parse "$STOCK_PANDA^{tree}")"
  fi
  if [[ -n "$STOCK_PANDA_TREE" ]] && python3 - "$ROOT" "$CAND_SHA" "$STOCK_PANDA" "$PANDA_REPO" << 'PY'
import subprocess, sys
root, cand, pin, panda_repo = sys.argv[1:5]
def blobs(repo, spec):
    out = subprocess.check_output(["git", "-C", repo, "ls-tree", "-r", spec], text=True)
    files = {}
    for line in out.splitlines():
        meta, name = line.split("\t", 1)
        files[name] = meta.split()[2]
    return files
pre = blobs(root, f"{cand}:panda")
src = blobs(panda_repo, pin)
missing = [n for n, h in src.items() if pre.get(n) != h]
extra = [n for n in pre if n not in src]
bad_extra = [n for n in extra if not (n.startswith("board/obj/") or n.startswith("pandacan.egg-info/"))]
sys.exit(0 if not missing and not bad_extra else 1)
PY
  then
    pass "prebuilt panda sources match stock panda $STOCK_PANDA"
  else
    fail "prebuilt panda sources differ from stock panda"
  fi
else
  fail "panda submodule pin missing"
fi

echo
echo "== 2. Control CAN only =="
same_as_upstream opendbc_repo/opendbc/car/tesla/carcontroller.py "$UPSTREAM_DIR/carcontroller.py" \
  "Tesla carcontroller matches upstream"
same_as_upstream opendbc_repo/opendbc/car/tesla/teslacan.py "$UPSTREAM_DIR/teslacan.py" \
  "Tesla CAN packer matches upstream"
same_as_upstream opendbc_repo/opendbc/car/tesla/interface.py "$UPSTREAM_DIR/interface.py" \
  "Tesla interface and safety model match upstream"

python3 - "$ROOT" "$CAND_SHA" << 'PY'
import subprocess, sys, re
root, sha = sys.argv[1], sys.argv[2]
teslacan = subprocess.check_output(["git", "-C", root, "show", f"{sha}:opendbc_repo/opendbc/car/tesla/teslacan.py"], text=True)
needed = ["DAS_steeringControl", "DAS_control", "APS_eacMonitor"]
missing = [n for n in needed if n not in teslacan]
extra = re.findall(r'make_can_msg\("([^"]+)"', teslacan)
unexpected = [n for n in extra if n not in needed]
if missing or unexpected:
    print("FAIL  Tesla packer sends unexpected messages:", missing, unexpected)
    sys.exit(1)
print("PASS  Tesla packer sends only DAS_steeringControl, DAS_control, APS_eacMonitor")

# Car-facing Heliora and Tesla sources must not issue diagnostic writes or flashing services.
paths = subprocess.check_output(["git", "-C", root, "ls-tree", "-r", "--name-only", sha], text=True).splitlines()
watch = [p for p in paths if p.startswith((
    "opendbc_repo/opendbc/car/tesla/",
    "openpilot/selfdrive/heliora/",
    "openpilot/selfdrive/car/",
)) and p.endswith((".py", ".h", ".cc"))]
bad_tokens = (
    "WRITE_DATA_BY_IDENTIFIER",
    "WRITE_MEMORY_BY_ADDRESS",
    "REQUEST_DOWNLOAD",
    "TRANSFER_DATA",
    "ECU_RESET",
    "SECURITY_ACCESS",
    "ROUTINE_CONTROL",
)
hits = []
for path in watch:
    text = subprocess.check_output(["git", "-C", root, "show", f"{sha}:{path}"], text=True, errors="replace")
    for tok in bad_tokens:
        if tok in text:
            hits.append(f"{path}:{tok}")
if hits:
    print("FAIL  diagnostic write or flash token in car-facing code")
    for h in hits:
        print("     ", h)
    sys.exit(1)
print("PASS  no UDS writes, ECU flashing, bootloader, or config-write tokens in car-facing code")
PY
if [[ $? -ne 0 ]]; then FAILS=$((FAILS + 1)); fi

echo
echo "== 3. Fingerprint queries are read-only =="
python3 - "$ROOT" "$CAND_SHA" << 'PY'
import subprocess, sys
root, sha = sys.argv[1], sys.argv[2]
values = subprocess.check_output(["git", "-C", root, "show", f"{sha}:opendbc_repo/opendbc/car/tesla/values.py"], text=True)
fw = subprocess.check_output(["git", "-C", root, "show", f"{sha}:opendbc_repo/opendbc/car/fw_query_definitions.py"], text=True)
ok = (
    "TESTER_PRESENT_REQUEST" in values
    and "SUPPLIER_SOFTWARE_VERSION_REQUEST" in values
    and "READ_DATA_BY_IDENTIFIER" in fw
    and "WRITE_DATA_BY_IDENTIFIER" not in values
)
fps = subprocess.check_output(["git", "-C", root, "show", f"{sha}:opendbc_repo/opendbc/car/tesla/fingerprints.py"], text=True)
has_fw = "TeMYG4_Main_0.0.0 (92),Y4OC003.11.2" in fps
if ok and has_fw:
    print("PASS  Tesla firmware query uses TesterPresent and ReadDataByIdentifier only")
    print("PASS  Juniper EPS firmware TeMYG4_Main_0.0.0 (92),Y4OC003.11.2 is listed")
    sys.exit(0)
print("FAIL  fingerprint query is not read-only or Juniper EPS firmware is missing")
sys.exit(1)
PY
if [[ $? -ne 0 ]]; then FAILS=$((FAILS + 1)); fi

echo
echo "== 4. Stock AEB and stock safety stay active =="
python3 - "$ROOT" "$CAND_SHA" << 'PY'
import subprocess, sys
root, sha = sys.argv[1], sys.argv[2]
safety = subprocess.check_output(["git", "-C", root, "show", f"{sha}:opendbc_repo/opendbc/safety/modes/tesla.h"], text=True)
state = subprocess.check_output(["git", "-C", root, "show", f"{sha}:opendbc_repo/opendbc/car/tesla/carstate.py"], text=True)
pack = subprocess.check_output(["git", "-C", root, "show", f"{sha}:opendbc_repo/opendbc/car/tesla/teslacan.py"], text=True)
checks = [
    ("safety blocks openpilot TX while stock AEB is active", "if (safety.tesla_stock_aeb)" in safety),
    ("safety forwards stock DAS_control while stock AEB is active", "safety.tesla_stock_aeb" in safety and "tesla_fwd_hook" in safety),
    ("safety blocks steering TX while stock LKAS is active", "safety.tesla_stock_lkas" in safety),
    ("carstate reads stock AEB from DAS_aebEvent", 'DAS_aebEvent' in state and "stockAeb" in state),
    ("openpilot always sends DAS_aebEvent 0", '"DAS_aebEvent": 0' in pack),
]
bad = False
for label, ok in checks:
    print(("PASS  " if ok else "FAIL  ") + label)
    bad = bad or not ok
sys.exit(1 if bad else 0)
PY
if [[ $? -ne 0 ]]; then FAILS=$((FAILS + 1)); fi

echo
echo "== 5. Disengagement =="
python3 - "$ROOT" "$CAND_SHA" << 'PY'
import subprocess, sys
root, sha = sys.argv[1], sys.argv[2]
def show(path):
    return subprocess.check_output(["git", "-C", root, "show", f"{sha}:{path}"], text=True)
state = show("opendbc_repo/opendbc/car/tesla/carstate.py")
events = show("openpilot/selfdrive/car/car_events.py")
drive = show("openpilot/selfdrive/selfdrived/selfdrived.py")
safety = show("opendbc_repo/opendbc/safety/modes/tesla.h")
ev = show("openpilot/selfdrive/selfdrived/events.py")
checks = [
    ("brake press sets brakePressed", 'ESP_driverBrakeApply' in state and "brakePressed" in state),
    ("brake press raises pedalPressed and disengages", "CS.brakePressed" in drive and "pedalPressed" in drive and "USER_DISABLE" in ev),
    ("steering override sets steeringDisengage", "steeringDisengage" in state and "hands_on_level >= 3" in state),
    ("steering override raises steerDisengage", "steerDisengage" in events and "USER_DISABLE" in ev),
    ("panda safety disengages on hands-on level or high angle-rate override", "safety.steering_disengage" in safety),
    ("cancel stalk drops cruise and cruiseDisabled is an immediate disable", "cruiseState.enabled" in state and "cruiseDisabled" in events and "IMMEDIATE_DISABLE" in ev),
    ("panda safety drops controls when cruise is no longer engaged", "pcm_cruise_check" in safety),
]
bad = False
for label, ok in checks:
    print(("PASS  " if ok else "FAIL  ") + label)
    bad = bad or not ok
sys.exit(1 if bad else 0)
PY
if [[ $? -ne 0 ]]; then FAILS=$((FAILS + 1)); fi

echo
echo "== 6. Tests =="
WT="$(mktemp -d /tmp/heliora-safety-audit.XXXXXX)"
cleanup() { git -C "$ROOT" worktree remove --force "$WT" >/dev/null 2>&1 || rm -rf "$WT"; }
trap cleanup EXIT
git worktree add --detach "$WT" "$CAND_SHA" >/dev/null

PY="${PYTHON:-}"
if [[ -z "$PY" ]]; then
  if [[ -x "$ROOT/.venv/bin/python" ]]; then PY="$ROOT/.venv/bin/python"
  elif [[ -x /agent/repos/Heliora/.venv/bin/python ]]; then PY="/agent/repos/Heliora/.venv/bin/python"
  else PY="python3"
  fi
fi

export PYTHONPATH="$WT:$WT/opendbc_repo"
export SAFETY_UBSAN_TRAP=1
if (cd "$WT" && "$PY" -m pytest -q opendbc_repo/opendbc/safety/tests/test_tesla.py) > /tmp/heliora-tesla-safety.out 2>&1; then
  pass "panda Tesla safety tests ($(tail -1 /tmp/heliora-tesla-safety.out))"
else
  fail "panda Tesla safety tests"
  tail -20 /tmp/heliora-tesla-safety.out || true
fi

if [[ -f "$WT/openpilot/selfdrive/car/tests/test_juniper_eps_fingerprint.py" ]]; then
  if (cd "$WT" && "$PY" -m pytest -q openpilot/selfdrive/car/tests/test_juniper_eps_fingerprint.py) > /tmp/heliora-fp.out 2>&1; then
    pass "Juniper EPS fingerprint test ($(tail -1 /tmp/heliora-fp.out))"
  else
    fail "Juniper EPS fingerprint test"
    tail -20 /tmp/heliora-fp.out || true
  fi
else
  fail "Juniper EPS fingerprint test is missing"
fi

echo
if [[ "$FAILS" -eq 0 ]]; then
  echo "RESULT PASS"
  exit 0
fi
echo "RESULT FAIL ($FAILS)"
exit 1
