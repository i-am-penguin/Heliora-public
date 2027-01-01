#!/usr/bin/env python3
"""On-device Heliora health check.

Looks at manager process state, cameras, driving models, panda safety mode, and faults.
Exit 0 when healthy, 1 when the install should be rolled back.

With --parked it checks each part once the car is on, and prints a line for each. It never rolls back.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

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

# service: what it is called on the parked check, and its VisionIPC stream if it's a camera
ONROAD_FEEDS = {
  "narrowRoadCameraState": ("road camera", 0),
  "wideRoadCameraState": ("wide road camera", 2),
  "cabinCameraState": ("cabin camera", 1),
  "modelV2": ("driving model", None),
  "driverStateV2": ("driver monitoring model", None),
}
FEED_HZ = 20.
MAX_FRAME_DROP = 1.  # percent of the camera frames, as in selfdrived, which warns the driver above it

# service: what it is called, and the options that use it. Each says itself whether its model is loaded
DETECTORS = {
  "helioraObjectTracks": ("people and objects", ("HelioraObjectDetector", "HelioraLongitudinalSafety", "HelioraStopSigns")),
  "helioraSpeedBumps": ("speed bumps", ("HelioraSpeedBumps",)),
  "helioraVisibility": ("poor visibility", ("HelioraFSDWeather",)),
  "helioraSiren": ("sirens", ("HelioraFSDEmergency",)),
}

# The panda counts too many interrupts from a CAN bus as a fault and remembers it until it restarts. It does nothing else
# with it (PERMANENT_FAULTS is 0), so once the bus is fine it's no reason to undo an installation. The parked check still fails.
INTERRUPT_RATE_FAULTS = {"interruptRateCan1": 0, "interruptRateCan2": 1, "interruptRateCan3": 2}
CAN_INTERRUPT_RATE = 16000  # per second, in panda/board/stm32h7/stm32h7_config.h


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
  sm = messaging.SubMaster(services + list(ONROAD_FEEDS))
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
    problems = _check_processes(sm) + _check_feeds(sm) + _check_panda(sm) + _check_faults(sm)
    if not problems:
      break

  _report_onroad(sm)
  return (len(problems) == 0), problems


def _blockers() -> str:
  try:
    from openpilot.common.params import Params
    return Params().get("HelioraOnroadBlockers") or "unknown"
  except Exception as e:
    return f"unknown ({e})"


def _detector_problem(sm, service: str) -> str | None:
  if not sm.alive[service]:
    return "it sends nothing"
  state = sm[service]
  # until the first drive there is no calibration, but by then the model is loaded
  if state.available or state.fallbackReason == "not calibrated":
    return None
  return f"not loaded: {state.fallbackReason or 'no reason given'}"


def _enabled_detectors() -> list[str]:
  from openpilot.common.params import Params
  params = Params()
  return [service for service, (_, options) in DETECTORS.items() if any(params.get_bool(o) for o in options)]


def _report_detectors(sm, report) -> None:
  enabled = _enabled_detectors()
  for service, (name, _) in DETECTORS.items():
    if service in enabled:
      report(f"detector for {name}", _detector_problem(sm, service))
    else:
      print(f"INFO  detector for {name}: off")
  for line in _detector_times():
    print(f"INFO  {line}")


def _detector_times() -> list[str]:
  """How long each network takes on this comma, from vision_runtime.py"""
  try:
    from openpilot.selfdrive.heliora.vision_runtime import status
    return [f"{s['net']}: {s['ms']:.0f} ms per look ({s['worst_ms']:.0f} at worst), {s['hz']:.1f} of {s['wanted_hz']:.1f} looks a second, {s['pauses']} pauses"
            for s in status()]
  except Exception:
    return []


def _report_onroad(sm) -> None:
  """Say why the car is on and the device stays offroad. It's for the driver to fix, so it doesn't fail the check."""
  ignition = any(ps.ignitionLine or ps.ignitionCan for ps in sm["pandaStates"])
  print(f"ignition: {ignition}, onroad: {sm['deviceState'].started}")
  if not ignition or sm["deviceState"].started:
    return
  blockers = _blockers()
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


def _check_feeds(sm) -> list[str]:
  # A process can run without producing anything, so look at what it sends
  if not sm["deviceState"].started:
    return []
  return [f"nothing from the {name}" for service, (name, _) in ONROAD_FEEDS.items() if not sm.alive[service]]


def _is_past_interrupt_fault(ps, fault: str) -> bool:
  """The panda once had too many interrupts from a CAN bus, but that bus is fine now"""
  if fault not in INTERRUPT_RATE_FAULTS:
    return False
  can = getattr(ps, f"canState{INTERRUPT_RATE_FAULTS[fault]}")
  return not can.busOff and max(can.irq0CallRate, can.irq1CallRate) <= CAN_INTERRUPT_RATE


def _bus_details(sm) -> list[str]:
  details = []
  for ps in sm["pandaStates"]:
    for bus, can in enumerate((ps.canState0, ps.canState1, ps.canState2)):
      details.append(f"CAN bus {bus}: {can.irq0CallRate} and {can.irq1CallRate} interrupts per second; since the panda started " +
                     f"{can.totalRxCnt} received, {can.totalTxCnt} sent, {can.totalErrorCnt} errors, last {can.lastStoredError}, " +
                     f"{can.canCoreResetCnt} resets{', bus off' if can.busOff else ''}")
  return details


def _check_panda(sm, allow_past_faults: bool = True) -> list[str]:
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
    past = [f for f in faults if allow_past_faults and _is_past_interrupt_fault(ps, f)]
    if fault_status != "none" and not (fault_status == "faultTemp" and past and past == faults):
      problems.append(f"panda[{i}] faultStatus={fault_status}")
    if active := [f for f in faults if f not in past]:
      problems.append(f"panda[{i}] faults={active}")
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


def _image_problem(stream: int) -> str | None:
  """The frames must also reach other processes: this imports the camera buffers as the driving model does"""
  from msgq.visionipc import VisionIpcClient
  client = VisionIpcClient("camerad", stream, True)
  deadline = time.monotonic() + 5
  while not client.connect(False):
    if time.monotonic() > deadline:
      return "no image stream"
    time.sleep(0.1)
  while time.monotonic() < deadline:
    buf = client.recv()
    if buf is not None:
      luma = bytes(buf.data[:buf.uv_offset:101])
      return "the image is blank" if max(luma) - min(luma) < 2 else None
  return "no image received"


def _measure_feeds(sm, seconds: float) -> dict[str, float]:
  first: dict[str, tuple[int, int]] = {}
  last: dict[str, tuple[int, int]] = {}
  end = time.monotonic() + seconds
  while time.monotonic() < end:
    sm.update(100)
    for service in ONROAD_FEEDS:
      if sm.updated[service]:
        last[service] = (sm[service].frameId, sm.logMonoTime[service])
        first.setdefault(service, last[service])
  rates = {}
  for service in ONROAD_FEEDS:
    frames, ns = (b - a for a, b in zip(first.get(service, (0, 0)), last.get(service, (0, 0)), strict=True))
    rates[service] = frames * 1e9 / ns if ns > 0 else 0.
  return rates


def _missing_features(messaging, seconds: float = 5.) -> list[str]:
  """What the car or the settings keep from working. It doesn't fail the check, but the driver must know before driving."""
  try:
    from opendbc.car.structs import car
    from openpilot.common.params import Params, UnknownKeyName
    from openpilot.selfdrive.heliora.feature_status import missing_features

    params = Params()
    def enabled(key: str) -> bool:
      try:
        return params.get_bool(key)
      except UnknownKeyName:
        return False

    sock = messaging.sub_sock("can", timeout=100)
    frames = []
    end = time.monotonic() + seconds
    while time.monotonic() < end:
      frames += [(c.address, c.dat, c.src) for m in messaging.drain_sock(sock, wait_for_one=True) for c in m.can]
    cp_bytes = params.get("CarParams")
    if cp_bytes is None:
      return ["unknown: the comma has not recognized the car yet"]
    with car.CarParams.from_bytes(cp_bytes) as CP:
      return missing_features(CP.openpilotLongitudinalControl, frames, enabled)
  except Exception as e:
    return [f"unknown ({e})"]


def check_parked(timeout_s: float, start_timeout_s: float = 60., measure_s: float = 10., drop_timeout_s: float = 45.) -> bool:
  messaging = _try_messaging()
  if messaging is None:
    print("FAIL  Heliora's messaging can't be loaded")
    return False

  results: list[bool] = []

  def report(name: str, problem: str | None, detail: str = "") -> None:
    results.append(problem is None)
    print(f"{'PASS' if problem is None else 'FAIL'}  {name}{': ' if problem or detail else ''}{problem or detail}", flush=True)

  sm = messaging.SubMaster(["managerState", "pandaStates", "selfdriveState", "deviceState", *ONROAD_FEEDS, *DETECTORS])

  def wait_for(condition, seconds: float) -> bool:
    end = time.monotonic() + seconds
    while time.monotonic() < end:
      sm.update(500)
      if condition():
        return True
    return False

  def ignition() -> bool:
    return sm.alive["pandaStates"] and any(ps.ignitionLine or ps.ignitionCan for ps in sm["pandaStates"])

  print("Stay in Park. Press the brake so that the car is ready to drive, and keep sitting in the driver's seat.", flush=True)
  if not wait_for(lambda: sm.seen["pandaStates"], 30):
    report("panda", "no messages from it")
    return False
  if not wait_for(ignition, timeout_s):
    report("car on", "the comma does not see that the car is on. If it was ready to drive, the car harness or the panda is the problem")
    return False
  report("car on", None)

  if not wait_for(lambda: sm["deviceState"].started, start_timeout_s):
    report("onroad start", f"still offroad because of: {_blockers()}")
    return False
  report("onroad start", None)

  # The models take a while to load. The detectors too, and they must run while the driving model is measured
  detectors = _enabled_detectors()
  wait_for(lambda: all(sm.alive[s] for s in [*ONROAD_FEEDS, *detectors]) and not _check_processes(sm) and not _check_panda(sm), start_timeout_s)
  rates = _measure_feeds(sm, measure_s)
  for service, (name, stream) in ONROAD_FEEDS.items():
    rate = rates[service]
    problem = None
    if rate == 0:
      problem = "nothing received"
    elif rate < 0.9 * FEED_HZ:
      problem = f"only {rate:.1f} frames per second instead of {FEED_HZ:.0f}"
    elif stream is not None:
      problem = _image_problem(stream)
    report(name, problem, f"{rate:.1f} frames per second")

  # The rates above come from the numbers of the camera frames, which don't show the ones that the driving model skipped.
  # It counts those over the last 10 s, so what it skipped while everything started gets time to fade.
  if rates["modelV2"] > 0:
    wait_for(lambda: sm["modelV2"].frameDropPerc <= MAX_FRAME_DROP, drop_timeout_s)
    dropped = sm["modelV2"].frameDropPerc
    running = [DETECTORS[s][0] for s in detectors if sm.alive[s] and sm[s].available]
    detail = f"{dropped:.1f}% of the camera frames skipped, with {f'the detector for {" and ".join(running)}' if running else 'no detector'} running"
    report("driving model keeps up", detail if dropped > MAX_FRAME_DROP else None, detail)

  sm.update(1000)
  report("panda", "; ".join(_check_panda(sm, allow_past_faults=False)) or None)
  for line in _bus_details(sm):
    print(f"INFO  {line}")
  _report_detectors(sm, report)
  report("processes", "; ".join(_check_processes(sm)) or None)
  report("still onroad", None if sm["deviceState"].started else f"went offroad because of: {_blockers()}")
  for line in _missing_features(messaging):
    print(f"NOT WORKING  {line}")
  alert = " ".join(t for t in (sm["selfdriveState"].alertText1, sm["selfdriveState"].alertText2) if t)
  if alert:
    print(f"INFO  alert on the screen: {alert}")
  return all(results)


def _camera_log(lines: int = 20) -> list[str]:
  """Only the text of camerad's own messages, since the rest of a log line identifies the device"""
  try:
    from openpilot.common.hardware.hw import Paths
    messages: list[str] = []
    for path in sorted(Path(Paths.swaglog_root()).glob("swaglog.*"))[-5:]:
      for line in path.read_text(errors="replace").splitlines():
        if '"camerad"' in line:
          entry = json.loads(line)
          if entry.get("ctx", {}).get("daemon") == "camerad":
            # the log files name it msg$s
            messages += [str(v) for k, v in entry.items() if k.split("$")[0] == "msg"]
    return messages[-lines:]
  except Exception as e:
    return [f"can't be read ({e})"]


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
  parser.add_argument("--parked", action="store_true", help="wait for the car to be on, then check each camera, the panda and the onroad start")
  args = parser.parse_args()

  if args.parked:
    ok = check_parked(args.timeout)
    print(f"PARKED CHECK {'PASS' if ok else 'FAIL'}")
    if not ok:
      print("\n  ".join(["last camera messages:", *_camera_log()]))
    return 0 if ok else 1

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
