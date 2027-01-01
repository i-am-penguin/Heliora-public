#!/usr/bin/env python3
"""
Replay a drive log through the Heliora overlay (FSDRuntime + DesireHelper) and check what it asks for.

Open loop: the recorded car does not react, so this finds wrong requests, not wrong outcomes.
Logs do not carry the params the car had while driving (Tesla lights, map limits), so those inputs stay unset.

  PYTHONPATH=. python -m tools.heliora_sim.replay_fsd                       # built-in synthetic drive
  PYTHONPATH=. python -m tools.heliora_sim.replay_fsd rlog.zst --out a.json  # your own log
  PYTHONPATH=. python -m tools.heliora_sim.replay_fsd rlog.zst --compare a.json

Run it with --out on one branch and --compare on another to see what a change does to the same drive.
The sealed holdout and the private user drives are refused by name. Never rename them to get around that.
"""
from __future__ import annotations

import argparse
import json
import math
import re
from collections.abc import Iterable
from typing import Any

import openpilot.cereal.messaging as messaging
from openpilot.cereal import log
from openpilot.selfdrive.controls.lib.desire_helper import DesireHelper
from openpilot.selfdrive.heliora.fsd_parity import TESLA_ACCEL_MAX, TESLA_ACCEL_MIN
from openpilot.selfdrive.heliora.fsd_runtime import FSDRuntime, apply_longitudinal

SERVICES = ("carState", "modelV2", "radarState", "driverMonitoringState", "navInstruction", "gpsLocation", "gpsLocationExternal",
            "helioraObjectTracks", "helioraMultiCamState")
ALIVE_S = 3.0
FORBIDDEN = re.compile(r"hold-?_?out|user-?_?drives?", re.IGNORECASE)

ON = dict.fromkeys(("HelioraFSD", "HelioraFSDTrafficControl", "HelioraFSDYield", "HelioraFSDAutoLaneChange", "HelioraFSDNav", "HelioraFSDVRU",
                    "HelioraFSDConstruction", "HelioraFSDWeather", "HelioraFSDMRM", "HelioraFSDSpeedProfileEnable", "HelioraFSDSchool",
                    "HelioraFSDMerge", "HelioraFSDNarrow", "HelioraFSDPassAround", "HelioraFSDEmergency", "HelioraFSDToll",
                    "HelioraFSDHazards", "HelioraUAE"), True)


class MemoryParams:
  """Params in a dict, so a replay neither reads nor changes the settings of the machine it runs on."""

  def __init__(self, values: dict[str, Any] | None = None):
    self.values: dict[str, Any] = ON | {"HelioraFSDSpeedProfile": 1} | (values or {})

  def get(self, key: str, block: bool = False, return_default: bool = False) -> Any:
    return self.values.get(key)

  def get_bool(self, key: str, block: bool = False) -> bool:
    return bool(self.values.get(key))

  def put(self, key: str, value: Any, block: bool = False) -> None:
    self.values[key] = value

  put_bool = put


class ReplaySM:
  """The part of SubMaster the overlay uses, fed from a log and timed by the log's own clock."""

  def __init__(self):
    self.data = {s: getattr(messaging.new_message(s).as_reader(), s) for s in SERVICES}
    self.logMonoTime = dict.fromkeys(SERVICES, 0)
    self.seen = dict.fromkeys(SERVICES, False)
    self.now = 0

  def __getitem__(self, service: str):
    return self.data[service]

  @property
  def alive(self) -> dict[str, bool]:
    return {s: self.seen[s] and (self.now - self.logMonoTime[s]) * 1e-9 < ALIVE_S for s in SERVICES}

  def feed(self, event) -> str:
    which = event.which()
    self.now = max(self.now, event.logMonoTime)
    if which in self.data:
      self.data[which], self.logMonoTime[which], self.seen[which] = getattr(event, which), event.logMonoTime, True
    return which


def refuse_private(name: str) -> None:
  if FORBIDDEN.search(name):
    raise ValueError(f"{name}: holdout and private user drives must not be replayed")


def replay(events: Iterable, params: dict[str, Any] | None = None) -> list[dict[str, Any]]:
  """One row per model frame."""
  store = MemoryParams(params)
  runtime, helper, sm = FSDRuntime(store), DesireHelper(), ReplaySM()
  rows = []
  start = None
  for event in events:
    if sm.feed(event) != "modelV2" or not sm.seen["carState"]:
      continue
    start = sm.now if start is None else start
    cs, model = sm["carState"], sm["modelV2"]
    out = runtime.update(sm)
    a_stock = float(model.action.desiredAcceleration)
    accel, stop = apply_longitudinal(a_stock, bool(model.action.shouldStop), out)
    before = helper.lane_change_state
    helper.update(cs, True, 0.5, auto_lane_change_dir=out.proposed_lane_change, nav_desire=out.desire)
    rows.append({
      "t": round((sm.now - start) * 1e-9, 3), "v": round(float(cs.vEgo), 3), "accel": round(accel, 4), "a_stock": round(a_stock, 4), "stop": stop,
      "proposal": out.proposed_lane_change, "desire": str(helper.desire), "advisory": out.advisory, "chime": out.lane_change_chime,
      "reasons": sorted(out.reasons), "blinker": "left" if cs.leftBlinker else "right" if cs.rightBlinker else "none",
      "started": before != log.LaneChangeState.laneChangeStarting and helper.lane_change_state == log.LaneChangeState.laneChangeStarting,
      "blindspot": [bool(cs.leftBlindspot), bool(cs.rightBlindspot)],
    })
  return rows


def violations(rows: list[dict[str, Any]]) -> list[str]:
  """Rules no drive may break."""
  found = []
  for r in rows:
    at = f"t={r['t']:.2f}"
    if not math.isfinite(r["accel"]):
      found.append(f"{at} acceleration is not a number")
    elif r["accel"] < min(TESLA_ACCEL_MIN, r["a_stock"]) - 1e-6 or r["accel"] > max(TESLA_ACCEL_MAX, r["a_stock"]) + 1e-6:
      found.append(f"{at} acceleration {r['accel']} outside the Tesla limits")
    if r["accel"] > r["a_stock"] + 1e-6:
      found.append(f"{at} overlay accelerates harder than the stock plan")
    if r["started"]:
      if r["blinker"] == "none":
        found.append(f"{at} lane change without the indicator")
      if (r["blinker"] == "left" and r["blindspot"][0]) or (r["blinker"] == "right" and r["blindspot"][1]):
        found.append(f"{at} lane change into an occupied side")
      if r["desire"] == "none":
        found.append(f"{at} lane change without a direction")
  return found


def synthetic_drive() -> list:
  """
  100 s of invented driving as real cereal events: cruise, a slow lead with an overtake the driver first
  ignores and then signals, a car in the blind spot, an unprompted blinker beside that car, and a stop.
  """
  events = []

  def add(service: str, t: float, fill) -> None:
    msg = messaging.new_message(service, valid=True)
    msg.logMonoTime = int((1000.0 + t) * 1e9)
    fill(getattr(msg, service))
    events.append(msg.as_reader())

  for i in range(2000):
    t = i * 0.05
    v = 30.0 if t < 70.0 else max(0.0, 30.0 - 1.5 * (t - 70.0))
    slow_lead = 10.0 <= t < 50.0

    def car(cs, t=t, v=v):
      cs.vEgo, cs.gearShifter, cs.vCruise = v, "drive", 110.0
      cs.standstill = v == 0.0
      cs.leftBlinker = 30.0 <= t < 36.0 or 55.0 <= t < 57.0
      cs.leftBlindspot = 40.0 <= t < 45.0 or 54.0 <= t < 60.0

    def model(m, t=t):
      m.laneLines = [{"y": [y]} for y in (-5.4, -1.8, 1.8, 5.4)]
      m.laneLineProbs = [0.9, 0.95, 0.95, 0.2]
      m.roadEdges = [{"y": [-9.0]}, {"y": [3.5]}]
      m.roadEdgeStds = [0.2, 0.2]
      m.action.desiredAcceleration = -1.5 if t > 70.0 else 0.2

    def radar(r, slow_lead=slow_lead, v=v):
      if slow_lead:
        r.leadOne.present, r.leadOne.dRel, r.leadOne.vLead = True, 70.0, v - 6.0

    def sides(mc, t=t):
      mc.canVisionActive, mc.autoLaneChangeState = True, 6
      mc.leftBlindspotLevel = int(40.0 <= t < 45.0 or 54.0 <= t < 60.0)

    add("carState", t, car)
    add("helioraMultiCamState", t + 0.001, sides)
    add("radarState", t + 0.001, radar)
    if i % 10 == 0:
      add("driverMonitoringState", t + 0.001, lambda _: None)
    add("modelV2", t + 0.002, model)
  return events


def compare(old: list[dict[str, Any]], new: list[dict[str, Any]], accel_tol: float = 0.05) -> list[str]:
  if len(old) != len(new):
    return [f"{len(old)} frames before, {len(new)} now"]
  changes = []
  for a, b in zip(old, new, strict=True):
    parts = [f"{k}: {a[k]!r} -> {b[k]!r}" for k in ("proposal", "desire", "stop", "advisory", "started") if a[k] != b[k]]
    if abs(a["accel"] - b["accel"]) > accel_tol:
      parts.append(f"accel: {a['accel']} -> {b['accel']}")
    if parts:
      changes.append(f"t={a['t']:.2f} " + ", ".join(parts))
  return changes


def main() -> int:
  parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  parser.add_argument("log", nargs="?", help="rlog file or route. Default: the synthetic drive")
  parser.add_argument("--out")
  parser.add_argument("--compare")
  args = parser.parse_args()
  if args.log:
    refuse_private(args.log)
    from openpilot.tools.lib.logreader import LogReader
    events: Iterable = LogReader(args.log, sort_by_time=True)
  else:
    events = synthetic_drive()
  rows = replay(events)
  bad = violations(rows)
  print(f"{len(rows)} frames, {sum(r['started'] for r in rows)} lane changes, min accel {min((r['accel'] for r in rows), default=0.0):.2f}, "
        + f"{len(bad)} violations")
  for line in bad[:20]:
    print("  " + line)
  if args.out:
    with open(args.out, "w") as f:
      json.dump(rows, f)
  if args.compare:
    with open(args.compare) as f:
      changes = compare(json.load(f), rows)
    print(f"{len(changes)} frames differ from {args.compare}")
    for line in changes[:40]:
      print("  " + line)
  return 1 if bad else 0


if __name__ == "__main__":
  raise SystemExit(main())
