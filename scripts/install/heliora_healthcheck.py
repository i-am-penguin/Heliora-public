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

# Only started once the car is on
ONROAD_REQUIRED = (
  "camerad",
  "encoderd",
  "modeld",
  "locationd",
  "paramsd",
  "plannerd",
  "radard",
  "controlsd",
  "selfdrived",
  "card",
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

  services = ["managerState", "pandaStates", "selfdriveState", "deviceState"]
  needed = ("managerState", "pandaStates", "deviceState")
  sm = messaging.SubMaster(services)
  deadline = time.monotonic() + timeout_s
  problems: list[str] = []

  # Processes take a while to start, and the panda may be flashed first, so a problem only counts if it's still there at the end
  while time.monotonic() < deadline:
    sm.update(1000)
    # seen, not updated: they come at different rates, so one update rarely has them all
    missing = [s for s in needed if not sm.seen[s]]
    if missing:
      problems = [f"timed out waiting for {', '.join(missing)}"]
      continue
    problems = _check_processes(sm) + _check_panda(sm) + _check_faults(sm)
    if not problems:
      break

  _report_onroad(sm)
  return (len(problems) == 0), problems


def _report_onroad(sm) -> None:
  """Say why the car is on and the device stays offroad. It's for the driver to fix, so it doesn't fail the check."""
  ignition = any(ps.ignitionLine or ps.ignitionCan for ps in sm["pandaStates"])
  print(f"ignition: {ignition}, onroad: {sm['deviceState'].started}")
  if not ignition or sm["deviceState"].started:
    return
  try:
    from openpilot.common.params import Params
    blockers = Params().get("HelioraOnroadBlockers") or "unknown"
  except Exception as e:
    blockers = f"unknown ({e})"
  print(f"NOTE: the car is on, but the device stays offroad because of: {blockers}")
  if "accepted_terms" in blockers or "completed_training" in blockers:
    print("NOTE: accept the terms and finish the training guide on the comma's screen")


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
  for name in ONROAD_REQUIRED:
    proc = procs.get(name)
    if proc is not None and proc.shouldBeRunning and not proc.running:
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
  parser.add_argument("--timeout", type=float, default=120.0, help="seconds to wait until everything is healthy")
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
