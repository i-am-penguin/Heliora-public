#!/usr/bin/env python3
"""
Replay a real Tesla drive through the whole longitudinal planner, with Tesla's own signals read from the recorded CAN.

replay_fsd.py checks the overlay alone and has no Tesla lights or limits, because those travel in params. This reads the
CAN messages with the car's own code, writes the same params that card writes, and runs LongitudinalPlanner twice: with
the overlay on and with it off. What the overlay adds on a real road is the difference.

Open loop: the recorded car does not react, so this finds wrong requests, not wrong outcomes.

  PYTHONPATH=. python -m tools.heliora_sim.replay_can rlog.zst --set HelioraUAESpeedLimitControl=1
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from typing import Any

from opendbc.car import gen_empty_fingerprint
from opendbc.car.can_definitions import CanData
from opendbc.car.tesla.interface import CarInterface
from openpilot.cereal import log
from openpilot.common.params import Params
from openpilot.common.prefix import OpenpilotPrefix
from openpilot.selfdrive.car.card import Car
from openpilot.selfdrive.controls.lib.longcontrol import LongCtrlState
from openpilot.selfdrive.controls.lib.longitudinal_planner import LongitudinalPlanner
from openpilot.selfdrive.heliora.fsd_runtime import FSDRuntime
from openpilot.selfdrive.heliora.uae import SpeedLimitTracker
from openpilot.selfdrive.test.driving_chain import FakeSM
from tools.heliora_sim.replay_fsd import refuse_private

PASSED_ON = ("modelV2", "radarState", "vehicleParameters", "driverMonitoringState", "gpsLocation", "gpsLocationExternal")
EXTRA_BRAKING = 0.3  # m/s^2


class CanToParams:
  """card's publishing of Tesla's signals, without its sockets."""

  def __init__(self, car_fingerprint: str):
    CP = CarInterface.get_params(car_fingerprint, gen_empty_fingerprint(), [], alpha_long=True, is_release=False, docs=False)
    self.CP, self.CI, self.params = CP, CarInterface(CP), Params()
    self.heliora_uae, self.speed_limit_tracker = True, SpeedLimitTracker()
    for name in ("speed_limit", "traffic_light", "stop_line", "wipers", "das_flags", "stop_sign", "tfl_ahead"):
      setattr(self, "published_" + name, None)

  def update(self, mono_time: int, can):
    state = self.CI.update([(mono_time, [CanData(c.address, bytes(c.dat), c.src) for c in can if c.src < 128])])
    Car.publish_speed_limit(self)
    Car.publish_fsd_can(self)
    return state


def row(planner: LongitudinalPlanner, t: float, car_state, params: Params) -> dict[str, Any]:
  out = planner.fsd.last_outputs
  return {
    "t": round(t, 2), "v": round(car_state.vEgo, 2), "a_car": round(car_state.aEgo, 2),
    "a": round(float(planner.output_a_target), 2), "stop": bool(planner.output_should_stop),
    "cap": round(out.v_cap_ms * 3.6, 1), "reasons": sorted(set(out.reasons)), "advisory": out.advisory,
    "light": params.get("HelioraDASTrafficLight", return_default=True), "line": params.get("HelioraDASStopLineM", return_default=True),
    "limit": params.get("HelioraUAESpeedLimitKph", return_default=True),
  }


def replay(events, settings: dict[str, Any] | None = None) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
  """
  Rows with the overlay on and with it off, one for every model frame. Always engaged, with the cruise speed at 130 km/h
  or the recorded one if it is lower.
  """
  events = list(events)
  CP = next(e.carParams for e in events if e.which() == "carParams")
  rows: tuple[list[dict[str, Any]], list[dict[str, Any]]] = ([], [])
  with OpenpilotPrefix():
    params = Params()
    params.put_bool("HelioraFSD", True, block=True)
    for key, value in (settings or {}).items():
      (params.put_bool if isinstance(value, bool) else params.put)(key, value, block=True)
    can, planners, sm = CanToParams(CP.carFingerprint), None, FakeSM()
    start, recorded = None, None
    for event in events:
      which, now = event.which(), event.logMonoTime
      if which == "can":
        car_state = can.update(now, event.can)
        continue
      if which == "carState":
        recorded = event.carState
      if which in PASSED_ON:
        sm.set(which, getattr(event, which), now)
      if which != "modelV2" or recorded is None:
        continue
      start = start or now
      car_state.vCruise = float(min(130.0, recorded.vCruise) if 5.0 < recorded.vCruise < 200.0 else 130.0)
      sm.set("carState", car_state, now)
      sm.set("controlsState", log.ControlsState(longControlState=LongCtrlState.pid), now)
      sm.set("selfdriveState", log.SelfdriveState(enabled=True, active=True, personality="standard"), now)
      if planners is None:
        planners = [LongitudinalPlanner(can.CP, init_v=car_state.vEgo) for _ in rows]
        planners[1].fsd = FSDRuntime(None)
      for planner, out in zip(planners, rows, strict=True):
        planner.update(sm)
        out.append(row(planner, (now - start) * 1e-9, car_state, params))
  return rows


def summary(on: list[dict[str, Any]], off: list[dict[str, Any]]) -> dict[str, Any]:
  frames, extra = max(1, len(on)), Counter()
  for a, b in zip(on, off, strict=True):
    if a["a"] < b["a"] - EXTRA_BRAKING:
      extra[",".join(a["reasons"]) or "none"] += 1
  return {
    "seconds": round(len(on) / 20, 1), "extra braking, % of time": round(100 * sum(extra.values()) / frames, 1),
    "by reason, s": {k: round(n / 20, 1) for k, n in extra.most_common(8)},
    "hardest, on and off": (min((r["a"] for r in on), default=0.0), min((r["a"] for r in off), default=0.0)),
    "stop asked, s, on and off": (sum(r["stop"] for r in on) / 20, sum(r["stop"] for r in off) / 20),
  }


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  parser.add_argument("log")
  parser.add_argument("--set", action="append", default=[], metavar="PARAM=1", help="switch another option on")
  parser.add_argument("--out", help="write every frame here")
  args = parser.parse_args()
  refuse_private(args.log)
  from openpilot.tools.lib.logreader import LogReader
  events = list(LogReader(args.log, sort_by_time=True))
  settings = {k: v == "1" for k, v in (s.split("=") for s in args.set)}
  on, off = replay(events, settings)
  print(json.dumps(summary(on, off), indent=1))
  if args.out:
    with open(args.out, "w") as f:
      json.dump({"on": on, "off": off}, f)


if __name__ == "__main__":
  main()
