#!/usr/bin/env python3
"""How long before steering ends does the driver hear about it?

Feeds made-up messages at their real rates to the car's own SelfdriveD, which decides on alerts and disengaging,
through the real SubMaster, so the timeouts are the real ones. Runs the same on a branch without the early alerts.

  python tools/heliora_sim/handover_eval.py                 # the scenarios
  python tools/heliora_sim/handover_eval.py --logs *.zst    # false alerts on recorded drives, from their modelV2
"""
from __future__ import annotations

import argparse
import math
import os
import sys
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
  sys.path.insert(0, str(REPO_ROOT))

import openpilot.cereal.messaging as messaging
from openpilot.cereal import log
from openpilot.cereal.services import SERVICE_LIST
from openpilot.common.realtime import DT_CTRL
from openpilot.selfdrive.modeld.constants import ModelConstants
from openpilot.selfdrive.selfdrived.selfdrived import SelfdriveD
from openpilot.selfdrive.test.driving_chain import car_params

State = log.SelfdriveState.OpenpilotState
AudibleAlert = log.SelfdriveState.AudibleAlert
WARMUP_S = 12.0  # the frequency checks average over up to 10 s
KPH = 1 / 3.6
NOT_SENT = ("alertDebug", "lateralManeuverPlan", "userBookmark")  # only sent on request


@dataclass
class Look:
  """What the camera and the driver do at one moment."""
  line_prob: float = 0.95
  edge_std: float = 0.4
  path_std: float = 0.2  # m, 2 s ahead
  curvature: float = 0.0
  camera: bool = True
  drop_perc: float = 0.0
  driver: dict[str, Any] = field(default_factory=dict)  # carState fields
  driver_monitoring: dict[str, Any] = field(default_factory=dict)


CLEAR = Look()
UNCLEAR = {"line_prob": 0.05, "edge_std": 2.0, "path_std": 1.1}
CURVE = 2.0 / (100 * KPH) ** 2  # 2 m/s^2 at 100 km/h


@dataclass(frozen=True)
class Scenario:
  name: str
  look: Callable[[float], Look]
  v_kph: float = 100.0
  duration: float = 14.0
  expect_alert: bool = True  # before any handover starts
  fault: bool = False  # ends in a fault that has to disengage


def frame_drops(t: float, drops: tuple[float, ...]) -> float:
  """frameDropPerc as modeld filters it, for one dropped frame at each time."""
  x = sum(0.05 / 10.05 * math.exp(-(t - d) / 10.0) for d in drops if t >= d)
  return 100 * x / (1 + x)


SCENARIOS = [
  # these end in a fault, where the 3 s handover must run as it always has
  Scenario("curve_road_lost_then_camera_dies", lambda t: Look(curvature=CURVE, camera=t < 7, **(UNCLEAR if t > 2 else {})), fault=True),
  Scenario("straight_road_lost_then_camera_dies", lambda t: Look(camera=t < 7, **(UNCLEAR if t > 2 else {})), fault=True),
  Scenario("curve_frames_drop_until_fault", lambda t: Look(curvature=CURVE, drop_perc=frame_drops(t, (1.0, 4.0, 7.0, 7.5, 8.0))), fault=True),
  Scenario("curve_camera_dies_at_once", lambda t: Look(curvature=CURVE, camera=t < 3), fault=True),
  # the car is unsure but nothing disengages it
  Scenario("curve_road_lost", lambda t: Look(curvature=CURVE, **(UNCLEAR if t > 2 else {}))),
  Scenario("straight_road_lost", lambda t: Look(**(UNCLEAR if t > 2 else {}))),
  # nothing here is worth an alert
  Scenario("clear_road", lambda t: CLEAR, expect_alert=False),
  Scenario("lines_gone_edge_clear", lambda t: Look(line_prob=0.02, path_std=0.8), expect_alert=False),
  Scenario("lines_and_edges_gone_path_sure", lambda t: Look(line_prob=0.02, edge_std=2.0), expect_alert=False),
  Scenario("road_lost_half_a_second", lambda t: Look(**(UNCLEAR if 2 < t < 2.5 else {})), expect_alert=False),
  Scenario("no_markings_at_25_kph", lambda t: Look(**UNCLEAR), v_kph=25, expect_alert=False),
  Scenario("one_dropped_frame", lambda t: Look(drop_perc=frame_drops(t, (2.0,))), expect_alert=False),
  Scenario("road_lost_driver_steering", lambda t: Look(driver={"steeringPressed": True}, **(UNCLEAR if t > 2 else {})), expect_alert=False),
]


class Handover:
  """One drive through SelfdriveD at 100 Hz."""

  def __init__(self) -> None:
    self.sd = SelfdriveD(car_params())
    self.sd.initialized = True
    self.sd.startup_event = None
    self.sd.state_machine.state = State.enabled
    self.sd.enabled = self.sd.active = True
    self.frame = 0
    self.defaults = {s: self._default(s) for s in self.sd.sm.services if s not in NOT_SENT}
    self.states: list[Any] = []
    self.alerts: list[Any] = []

  def _default(self, service: str) -> Any:
    if service == "pandaStates":
      msg = messaging.new_message(service, 1, valid=True)
      config = self.sd.CP.safetyConfigs[0]
      msg.pandaStates[0].controlsAllowed = True
      msg.pandaStates[0].safetyModel = config.safetyModel
      msg.pandaStates[0].safetyParam = config.safetyParam
      msg.pandaStates[0].alternativeExperience = self.sd.CP.alternativeExperience
      return msg
    try:
      msg = messaging.new_message(service, valid=True)
    except Exception:  # a list
      return messaging.new_message(service, 0, valid=True)
    if service == "deviceState":
      msg.deviceState.freeSpacePercent = 50
    elif service == "extrinsicsCalibration":
      msg.extrinsicsCalibration.calStatus = "calibrated"
      msg.extrinsicsCalibration.rpyCalib = [0.0, 0.0, 0.0]
    elif service == "deviceMotion":
      msg.deviceMotion.posenetOK = msg.deviceMotion.inputsOK = True
    elif service == "vehicleParameters":
      msg.vehicleParameters.valid = True
    elif service == "controlsState":
      msg.controlsState.lateralControlState.init("angleState")
    return msg

  @staticmethod
  def model(look: Look, v: float) -> Any:
    msg = messaging.new_message("modelV2", valid=True)
    model = msg.modelV2
    times = np.array(ModelConstants.T_IDXS)
    model.position.t = times.tolist()
    model.position.x = (times * v).tolist()
    model.position.yStd = (look.path_std * times / 2.0).tolist()
    model.laneLineProbs = [0.0, look.line_prob, look.line_prob, 0.0]
    model.roadEdgeStds = [look.edge_std, look.edge_std]
    model.frameDropPerc = look.drop_perc
    model.action.desiredCurvature = look.curvature
    return msg

  def step(self, look: Look, v: float) -> None:
    msgs = []
    for service, msg in self.defaults.items():
      if self.frame % max(1, round(1 / (SERVICE_LIST[service].frequency * DT_CTRL))):
        continue
      if service == "modelV2":
        if not look.camera:
          continue
        msg = self.model(look, v)
      elif service == "driverMonitoringState" and look.driver_monitoring:
        msg = messaging.new_message(service, valid=True)
        for name, value in look.driver_monitoring.items():
          setattr(msg.driverMonitoringState, name, value)
      msgs.append(msg.as_reader())
    self.sd.sm.update_msgs(100.0 + self.frame * DT_CTRL, msgs)

    cs = messaging.new_message("carState").carState
    cs.canValid = True
    cs.vEgo = v
    cs.gearShifter = "drive"
    cs.cruiseState.available = cs.cruiseState.enabled = True
    for name, value in look.driver.items():
      setattr(cs, name, value)
    # SelfdriveD.step without the sockets
    self.sd.update_events(cs)
    self.sd.enabled, self.sd.active = self.sd.state_machine.update(self.sd.events)
    self.sd.update_alerts(cs)
    self.sd.CS_prev = cs
    self.frame += 1

  def run(self, scenario: Scenario) -> Handover:
    v = scenario.v_kph * KPH
    for _ in range(round(WARMUP_S / DT_CTRL)):
      self.step(Look(curvature=scenario.look(0.0).curvature), v)
    # the frequency checks need a few seconds of messages before they pass, and that can disengage
    assert not self.sd.events.contains("softDisable"), self.sd.events.names
    self.sd.state_machine.state = State.enabled
    self.sd.enabled = self.sd.active = True
    for i in range(round(scenario.duration / DT_CTRL)):
      self.step(scenario.look(i * DT_CTRL), v)
      self.states.append(self.sd.state_machine.state)
      self.alerts.append(self.sd.AM.current_alert)
    return self

  def first(self, wanted: Callable[[Any], bool], values: list[Any]) -> float | None:
    return next((i * DT_CTRL for i, value in enumerate(values) if wanted(value)), None)

  @property
  def first_alert(self) -> float | None:
    return self.first(lambda a: a.audible_alert != AudibleAlert.none and a.alert_text_1 != "", self.alerts)

  @property
  def handover_start(self) -> float | None:
    return self.first(lambda s: s == State.softDisabling, self.states)

  @property
  def steering_ends(self) -> float | None:
    return self.first(lambda s: s == State.disabled, self.states)


def evaluate(scenario: Scenario) -> dict[str, Any]:
  h = Handover().run(scenario)
  alert, start, end = h.first_alert, h.handover_start, h.steering_ends
  warning = None if alert is None or end is None else end - alert
  early = alert is not None and (start is None or alert < start)
  ok = early == scenario.expect_alert and (end is not None) == scenario.fault
  texts = list(dict.fromkeys(a.alert_text_1 for a in h.alerts if a.alert_text_1))
  return {"name": scenario.name, "alert": alert, "handover_start": start, "steering_ends": end, "warning": warning, "ok": ok, "texts": texts}


def false_alerts(paths: list[str]) -> None:
  from openpilot.selfdrive.heliora.driving_confidence import DrivingConfidence, RoadView
  from openpilot.tools.lib.logreader import LogReader
  minutes, total = 0.0, 0
  for path in paths:
    v, last, was, alerts, driven = 0.0, None, RoadView.clear, 0, 0.0
    monitor = DrivingConfidence(1 / ModelConstants.MODEL_RUN_FREQ)
    for msg in LogReader(path, sort_by_time=True):
      if msg.which() == "carState":
        v = msg.carState.vEgo
      elif msg.which() == "modelV2":
        if last is not None:
          driven += min(msg.logMonoTime * 1e-9 - last, 0.1)
        last = msg.logMonoTime * 1e-9
        monitor.update(msg.modelV2, True, 0.0, v, True)
        alerts += monitor.road != RoadView.clear and was == RoadView.clear
        was = monitor.road
    print(f"{os.path.basename(path)}: {alerts} alerts in {driven / 60:.1f} min")
    minutes += driven / 60
    total += alerts
  print(f"{total} alerts in {minutes:.1f} minutes")


def main() -> int:
  parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  parser.add_argument("--logs", nargs="+")
  args = parser.parse_args()
  if args.logs:
    false_alerts(args.logs)
    return 0

  def show(x: float | None) -> str:
    return "none" if x is None else f"{x:.2f}"
  rows = [evaluate(s) for s in SCENARIOS]
  print("| Scenario | First alert (s) | 3 s handover starts (s) | Steering ends (s) | Warning before steering ends (s) | Alerts | Status |")
  print("|---|---:|---:|---:|---:|---|:---:|")
  for r in rows:
    print(f"| {r['name']} | {show(r['alert'])} | {show(r['handover_start'])} | {show(r['steering_ends'])} | {show(r['warning'])} | " +
          f"{', '.join(r['texts']) or 'none'} | {'PASS' if r['ok'] else 'FAIL'} |")
  failed = sum(not r["ok"] for r in rows)
  print(f"{len(rows) - failed} of {len(rows)} handover scenarios pass")
  return 1 if failed else 0


if __name__ == "__main__":
  raise SystemExit(main())
