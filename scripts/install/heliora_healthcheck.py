#!/usr/bin/env python3
"""On-device Heliora health check.

Looks at manager process state, panda safety mode, and faults.
Exit 0 when healthy, 1 when the install should be rolled back.
"""
from __future__ import annotations

import argparse
import sys
import time

ALWAYS_REQUIRED = (
  "manager",
  "pandad",
  "hardwared",
  "logmessaged",
  "ui",
)

OFFROAD_OK_SAFETY = {
  "silent",
  "elm327",
  "noOutput",
  "tesla",
}

ONROAD_REQUIRED_SAFETY = "tesla"


def _try_messaging():
  try:
    import openpilot.cereal.messaging as messaging
    return messaging
  except Exception:
    return None


def _pgrep_running(name: str) -> bool:
  try:
    import subprocess
    out = subprocess.check_output(["pgrep", "-f", name], stderr=subprocess.DEVNULL)
    return bool(out.strip())
  except Exception:
    return False


def check_with_cereal(timeout_s: float) -> tuple[bool, list[str]]:
  messaging = _try_messaging()
  if messaging is None:
    return False, ["cereal messaging is not available"]

  sm = messaging.SubMaster(["managerState", "pandaStates", "selfdriveState", "deviceState"])
  deadline = time.monotonic() + timeout_s
  problems: list[str] = []

  while time.monotonic() < deadline:
    sm.update(1000)
    if sm.updated["managerState"] and sm.updated["pandaStates"]:
      break
  else:
    return False, ["timed out waiting for managerState and pandaStates"]

  problems.extend(_check_processes(sm))
  problems.extend(_check_panda(sm))
  problems.extend(_check_faults(sm))
  return (len(problems) == 0), problems


def _check_processes(sm) -> list[str]:
  problems: list[str] = []
  procs = {p.name: p for p in sm["managerState"].processes}
  if not procs:
    return ["managerState has no processes"]

  for name in ALWAYS_REQUIRED:
    if name == "manager":
      if not _pgrep_running("manager.py"):
        problems.append("manager.py is not running")
      continue
    proc = procs.get(name)
    if proc is None:
      problems.append(f"process {name} is missing from managerState")
      continue
    if proc.shouldBeRunning and not proc.running:
      problems.append(f"process {name} should be running but is not (exit {proc.exitCode})")
  return problems


def _check_panda(sm) -> list[str]:
  problems: list[str] = []
  pandas = list(sm["pandaStates"])
  if not pandas:
    return ["no pandaStates received"]

  started = False
  try:
    started = bool(sm["deviceState"].started)
  except Exception:
    started = False

  for i, ps in enumerate(pandas):
    mode = str(ps.safetyModel)
    fault_status = str(ps.faultStatus)
    faults = [str(f) for f in ps.faults]
    if fault_status not in ("none", "FaultStatus.none"):
      problems.append(f"panda[{i}] faultStatus={fault_status}")
    if faults:
      problems.append(f"panda[{i}] faults={faults}")
    if ps.heartbeatLost:
      problems.append(f"panda[{i}] heartbeatLost")
    if started:
      if mode != ONROAD_REQUIRED_SAFETY:
        problems.append(f"panda[{i}] onroad safety mode is {mode}, expected {ONROAD_REQUIRED_SAFETY}")
    elif mode not in OFFROAD_OK_SAFETY:
      problems.append(f"panda[{i}] offroad safety mode {mode} is unexpected")
  return problems


def _check_faults(sm) -> list[str]:
  problems: list[str] = []
  try:
    events = sm["selfdriveState"].alertType
    # An empty alert is fine. Persistent error alerts after boot are not.
    if events and "fault" in str(events).lower():
      problems.append(f"selfdrive alert: {events}")
  except Exception:
    pass
  return problems


def check_with_pgrep() -> tuple[bool, list[str]]:
  problems: list[str] = []
  for name in ("manager.py", "pandad", "hardwared", "ui"):
    if not _pgrep_running(name):
      problems.append(f"{name} is not running")
  return (len(problems) == 0), problems


def main() -> int:
  parser = argparse.ArgumentParser(description="Heliora on-device health check")
  parser.add_argument("--timeout", type=float, default=45.0, help="seconds to wait for cereal")
  parser.add_argument("--allow-pgrep-fallback", action="store_true",
                      help="if cereal is unavailable, fall back to process checks")
  args = parser.parse_args()

  ok, problems = check_with_cereal(args.timeout)
  if not ok and args.allow_pgrep_fallback and problems == ["cereal messaging is not available"]:
    ok, problems = check_with_pgrep()

  if ok:
    print("HEALTHCHECK PASS")
    return 0

  print("HEALTHCHECK FAIL")
  for p in problems:
    print(f" - {p}")
  return 1


if __name__ == "__main__":
  sys.exit(main())
