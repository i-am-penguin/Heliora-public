"""
Lane changes and merges in traffic, closed loop: joining a faster road, a lane that ends, a busy lane beside us, and
Tesla signals that are missing or frozen.

Real code: everything that road_test/car.py runs, plus DesireHelper, the FSD overlay and Tesla's CAN signal handling.
Modelled: the camera, the driver who switches the indicator on, the steering of the driving model during a change (a
smooth move over CROSS_S), Tesla's blind spot zone, and the drivers around us. The car never sees behind: the only thing
it is told about the lane beside it is Tesla's blind spot warning, twice a second.

  PYTHONPATH=. python -m tools.heliora_sim.merge_scenarios              the settings as shipped
  PYTHONPATH=. python -m tools.heliora_sim.merge_scenarios --detector   with the object detector, which is off by default
"""
from __future__ import annotations

import argparse
import copy
import inspect
import json
import math
import os
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field

import numpy as np

from opendbc.can import CANPacker
from openpilot.cereal import custom, log
from openpilot.selfdrive.controls.lib.desire_helper import DesireHelper
from openpilot.selfdrive.heliora.tesla_can_vision import TeslaCanVisionParser
from tools.heliora_sim.physics import DT_MODEL, DT_SIM, MODEL_Y_LENGTH_M, MODEL_Y_WIDTH_M
from tools.heliora_sim.road_test import car as road_car
from tools.heliora_sim.road_test.drive import _Plant, harsh_limits
from tools.heliora_sim.road_test.situations.build import user
from tools.heliora_sim.road_test.world import KPH, LANE_M, Actor, At, Scenario, Speed, overlap_m

CROSS_S = 4.5  # the driving model's time to move over one lane
LANE_ROOM_M = (LANE_M - MODEL_Y_WIDTH_M) / 2.0
ZONE_AHEAD_M, ZONE_BEHIND_M = 2.0, 12.0  # Tesla's blind spot zone, centre to centre
ZONE_TTC_S = 2.5  # and a car that gets there within this time
STATUS_PERIOD_S = 0.5  # DAS_status comes at 2 Hz on recorded drives
ALC_NO_LANES, ALC_ONLY_LEFT, ALC_ONLY_RIGHT, ALC_BOTH = 1, 6, 7, 8
TAPER_M = 60.0  # the length over which an ending lane narrows
LANES_X = np.concatenate([np.arange(0.0, 20.0, 2.5), np.arange(20.0, 200.0, 10.0)])


@dataclass
class Merge:
  name: str
  family: str
  v_kph: float
  actors: list[Actor] = field(default_factory=list)
  side: str = "left"
  set_kph: float = 0.0
  signal_at: float = 1.0  # when the driver switches the indicator on
  lane_ends_m: float = math.inf  # from the start to where the lane has no width left
  faults: tuple[tuple[str, float, float], ...] = ()  # (frozen or missing, from s, to s): what DAS_status does
  route: str = ""  # the maneuver type the route gives, at merge_m
  merge_m: float = math.inf
  duration: float = 24.0
  expect_change: bool | None = None  # whether the change has to happen, or must not, None when either is fine
  limit_kph: float = 0.0


@dataclass
class Outcome:
  name: str
  family: str
  collision: str = ""
  changed: bool = False
  started_blind: bool = False  # started by itself while the signal was missing or frozen
  lane_departure: bool = False
  ran_out_of_lane: bool = False
  harsh_brakes: int = 0
  max_decel: float = 0.0
  jerk_p95: float = 0.0
  forced_brake: float = 0.0  # hardest braking by a car behind, caused by us
  min_gap_s: float = math.inf  # smallest time gap to the car ahead or behind in the lane we moved into, while moving into it
  changed_at: float = math.inf
  aborted: int = 0  # started to move over and had to go back
  v_at_merge_kph: float = math.nan
  problems: list[str] = field(default_factory=list)


class ParamsNow:
  """Params whose values are there at once. The real ones are written later by a thread, and the simulation is faster than that."""

  def __init__(self, real):
    self.real, self.now = real, {}

  def get(self, key, *args, **kwargs):
    return self.now[key] if key in self.now else self.real.get(key, *args, **kwargs)

  def put(self, key, value, *args, **kwargs):
    self.now[key] = value

  put_bool = put

  def __getattr__(self, name):
    return getattr(self.real, name)


class TeslaStatus:
  """DAS_status as real CAN frames at 2 Hz, through the car's own parser."""

  def __init__(self, sc: Merge):
    self.sc = sc
    self.packer = CANPacker("tesla_model3_party")
    self.parser = TeslaCanVisionParser()
    self.sent_t, self.counter, self.frame = -math.inf, 0, None
    self.last = (0, 0, ALC_NO_LANES)

  def frozen(self, t: float, kind: str) -> bool:
    return any(k == kind and a <= t < b for k, a, b in self.sc.faults)

  def update(self, t: float, left: bool, right: bool, lanes: tuple[bool, bool]):
    frames = []
    if t - self.sent_t >= STATUS_PERIOD_S - 1e-6 and not self.frozen(t, "missing"):
      self.sent_t = t
      if self.frame is None or not self.frozen(t, "frozen"):
        self.counter = (self.counter + 1) % 16
        state = {(True, True): ALC_BOTH, (True, False): ALC_ONLY_LEFT, (False, True): ALC_ONLY_RIGHT}.get(lanes, ALC_NO_LANES)
        self.last = (int(left), int(right), state)
        self.frame = self.packer.make_can_msg("DAS_status", 2, {
          "DAS_blindSpotRearLeft": left, "DAS_blindSpotRearRight": right, "DAS_autoLaneChangeState": state, "DAS_statusCounter": self.counter,
        })
      frames = [self.frame]
    return self.parser.update([(int((t + 1.0) * 1e9), frames)])


def beside(ego, actors: Sequence[Actor], side: int) -> bool:
  for act in actors:
    if not 0.5 * LANE_M < side * (act.d - ego.d) < 1.5 * LANE_M:
      continue
    ahead = act.s - ego.s
    if -ZONE_BEHIND_M - max(0.0, act.v - ego.v) * ZONE_TTC_S < ahead < ZONE_AHEAD_M + act.length / 2.0:
      return True
  return False


PARAMS_SET = ("HelioraFSD", "HelioraUAEFusedLimitKph", "HelioraFSDAutoLaneChangeDir", "HelioraFSDDesire")


class MergingCar(road_car.Car):
  """road_test's car with an indicator, lane lines on both sides and lane changes."""

  def __init__(self, stack, sc: Scenario, merge: Merge, mode: str):
    super().__init__(stack, sc, mode)
    from openpilot.common.params import Params
    self.params = Params()
    self.params.put_bool("HelioraFSD", True, block=True)
    self.params.put("HelioraUAEFusedLimitKph", int(merge.limit_kph), block=True)
    for key in PARAMS_SET[2:]:
      self.params.put(key, "none", block=True)
    self.params = self.planner.fsd.params = ParamsNow(self.params)
    self.merge, self.helper, self.tesla = merge, DesireHelper(), TeslaStatus(merge)
    self.takes_known = "left_known" in inspect.signature(DesireHelper.update).parameters
    self.sign = 1 if merge.side == "left" else -1
    self.lane = 0.0  # centre of the lane we are in
    self.crossing_t = -1.0
    self.changed = False
    self.started_t = math.inf
    self.settled_t = 0.0
    self.aborted = 0
    self.target_d = self.target_vd = 0.0
    self.starting = False

  def _car_state(self, ego, left_bsm, right_bsm):
    CS = super()._car_state(ego, left_bsm, right_bsm)
    on = self.indicator and not self.changed
    CS.leftBlinker, CS.rightBlinker = on and self.sign > 0, on and self.sign < 0
    return CS

  def _lines(self, ego):
    """Lane lines and road edges, positive to the right. There is one lane beside us, on the side we want to go to."""
    s = ego.s + LANES_X
    own, other = self.sign * LANE_M / 2.0, self.sign * LANE_M * 1.5
    shrink = np.clip((s - (self.merge.lane_ends_m - TAPER_M)) / TAPER_M, 0.0, 1.0) * LANE_M
    outer = -own + self.sign * shrink
    a, b, c = sorted((outer, np.full_like(s, own), np.full_like(s, other)), key=lambda y: -float(y[0]))  # left to right
    return [-(y - ego.d) for y in (a, b, c)]

  def _model(self, ego, vehicles, road):
    if self.crossing_t >= 0.0:
      # The driving model predicts leads in 2 and 4 s along its own path, which now goes to the other lane
      vehicles = [{**v, "vd": v["vd"] - self.target_vd} for v in vehicles]
    m = super()._model(ego, vehicles, road)
    lines = self._lines(ego)
    here = next(i for i in range(2) if lines[i][0] <= 0.0 <= lines[i + 1][0]) if lines[0][0] <= 0.0 <= lines[2][0] else 0
    far_left, far_right = lines[0] - 3.0, lines[2] + 3.0
    shown = [lines[0], lines[1], lines[2], far_right] if here == 1 else [far_left, lines[0], lines[1], lines[2]]
    m.init("laneLines", 4)
    for line, y in zip(m.laneLines, shown, strict=True):
      line.x, line.y = LANES_X.tolist(), y.tolist()
    m.laneLineProbs = [0.95, 0.95, 0.95, 0.05] if here == 1 else [0.05, 0.95, 0.95, 0.95]
    m.laneLineStds = [0.1] * 4
    m.init("roadEdges", 2)
    for edge, y in zip(m.roadEdges, (lines[0] - 0.6, lines[2] + 0.6), strict=True):
      edge.x, edge.y = LANES_X.tolist(), y.tolist()
    m.roadEdgeStds = [0.2, 0.2]
    m.position.y = [-(self.target_d - ego.d)] * len(road_car.PLAN_T)
    m.meta.laneChangeState = self.helper.lane_change_state
    m.meta.laneChangeDirection = self.helper.lane_change_direction
    return m

  def _plan(self, t, ego, actors, road, left_bsm, right_bsm):
    self.indicator = t >= self.merge.signal_at
    self.sm.now = t
    in_target = abs(ego.d - self.sign * LANE_M) < LANE_M / 2.0
    lanes = (self.sign > 0) != in_target, (self.sign < 0) != in_target
    vision = self.tesla.update(t, beside(ego, actors, 1), beside(ego, actors, -1), lanes)
    left_bsm, right_bsm = bool(self.tesla.last[0]), bool(self.tesla.last[1])  # CarState keeps the last value it got
    mc = custom.HelioraMultiCamState.new_message(
      canVisionActive=vision.valid, leftLaneChangeBlocked=vision.left_lane_change_blocked, rightLaneChangeBlocked=vision.right_lane_change_blocked,
      leftBlindspotLevel=vision.left_blindspot_level, rightBlindspotLevel=vision.right_blindspot_level,
      autoLaneChangeState=vision.auto_lane_change_state)
    self.sm["helioraMultiCamState"] = mc
    self.sm.alive["helioraMultiCamState"] = self.sm.seen["helioraMultiCamState"] = True
    self.sm.logMonoTime["helioraMultiCamState"] = int(t * 1e9)
    if self.merge.route:
      left = self.merge.merge_m - ego.s
      self.sm["navInstruction"] = log.NavInstruction.new_message(
        maneuverType=self.merge.route if left > 0 else "", maneuverModifier="", maneuverDistance=max(left, 0.0),
        lanes=[{"active": True}] if left > 0 else [])
      self.sm.alive["navInstruction"] = left > 0
      self.sm.logMonoTime["navInstruction"] = int(t * 1e9)

    super()._plan(t, ego, actors, road, left_bsm, right_bsm)

    lines = self.sm["modelV2"].laneLineProbs
    kwargs = {"left_known": vision.valid, "right_known": vision.valid} if self.takes_known else {}
    prob = max(0.0, 1.0 - self.crossing_t / CROSS_S) if self.crossing_t >= 0.0 else 0.0
    self.helper.update(self._car_state(ego, left_bsm, right_bsm), True, prob,
                       left_multicam_blocked=vision.left_lane_change_blocked, right_multicam_blocked=vision.right_lane_change_blocked,
                       auto_lane_change_dir=self.params.get("HelioraFSDAutoLaneChangeDir", return_default=True), follow_indicator=True,
                       left_lane=lines[0] > 0.5, right_lane=lines[3] > 0.5, **kwargs)
    was, self.starting = self.starting, self.helper.lane_change_state == log.LaneChangeState.laneChangeStarting
    if self.starting and not was and not self.changed:
      self.crossing_t, self.started_t = 0.0, t
    if self.crossing_t >= 0.0:
      # An aborted change goes back the way it came
      self.crossing_t += DT_MODEL if self.starting or self.crossing_t > 0.6 * CROSS_S else -DT_MODEL
      self.changed = self.changed or self.crossing_t >= CROSS_S
      u, was_d = min(1.0, max(0.0, self.crossing_t / CROSS_S)), self.target_d
      self.target_d = self.sign * LANE_M * (10 * u ** 3 - 15 * u ** 4 + 6 * u ** 5)
      self.target_vd = (self.target_d - was_d) / DT_MODEL
      if self.crossing_t < 0.0 or self.crossing_t >= CROSS_S:
        self.aborted += self.crossing_t < 0.0
        self.crossing_t, self.settled_t = -1.0, t + 3.0
    v = max(6.0, ego.v)
    self.raw_curvature = -(0.95 ** 2 / v ** 2 * (self.target_d - ego.d) - 2.0 * 0.95 ** 2 / v * ego.psi)


def drive(sc: Merge, stack, mode: str = "shipped") -> Outcome:
  sc = copy.deepcopy(sc)
  world = Scenario(sc.name, "", sc.family, "", sc.v_kph, sc.actors, duration=sc.duration, set_kph=sc.set_kph)
  out = Outcome(sc.name, sc.family)
  controls, plant = MergingCar(stack, world, sc, mode), _Plant(world)
  ego = plant.state
  sign = controls.sign
  accel, speed, emergency = [], [], []
  emergency_until = -1.0
  for i in range(round(sc.duration / DT_SIM)):
    t = i * DT_SIM
    for act in sc.actors:
      act.step(t, DT_SIM, ego.s, ego.d, ego.v)
    steer, a_cmd = controls.update(t, ego, sc.actors, world.road, False, False)
    ego = plant.drive(steer, a_cmd)
    controls.pull = plant.pull
    accel.append(ego.a if ego.v > 0.01 else 0.0)
    speed.append(ego.v)
    moving_in = controls.crossing_t >= 0.0 or controls.changed
    for act in sc.actors:
      gap = abs(act.s - ego.s) - (MODEL_Y_LENGTH_M + act.length) / 2.0
      if overlap_m(ego.d, act.d, act.width) > 0.0 and gap <= 0.0:
        out.collision = act.name
      if moving_in and abs(act.d - sign * LANE_M) < 1.0 and abs(ego.d - act.d) < 2.2:
        behind = act.s < ego.s
        out.min_gap_s = min(out.min_gap_s, max(0.0, gap) / max(act.v if behind else ego.v, 1.0))
        if behind:
          out.forced_brake = max(out.forced_brake, -act.a)
      closing = ego.v - act.v
      if act.s > ego.s and overlap_m(ego.d, act.d, act.width) > 0.0 and closing > 0.3 and (
          gap / closing < 3.0 or closing ** 2 / (2.0 * max(0.5, gap - 2.0)) > 3.0):
        emergency_until = t + 1.0
    emergency.append(t <= emergency_until)
    if out.collision:
      break
    if ego.s + MODEL_Y_LENGTH_M / 2.0 > sc.lane_ends_m - TAPER_M / 2.0 and abs(ego.d) < LANE_M / 2.0:
      out.ran_out_of_lane = True  # the lane is now narrower than the car
      break
    if math.isnan(out.v_at_merge_kph) and ego.s >= sc.merge_m:
      out.v_at_merge_kph = ego.v * 3.6
    # Between the lanes counts as a departure unless a change is under way
    if controls.crossing_t < 0.0 and t > controls.settled_t and min(abs(ego.d), abs(ego.d - sign * LANE_M)) > LANE_ROOM_M:
      out.lane_departure = True

  a, v = np.array(accel), np.array(speed)
  tenth, one = round(0.1 / DT_SIM), round(1.0 / DT_SIM)
  jerk = (a[tenth:] - a[:-tenth]) / 0.1 if len(a) > tenth else np.zeros(1)
  out.jerk_p95 = float(np.percentile(np.abs(jerk), 95))
  out.max_decel = float(max(0.0, -a.min()))
  raw, was = np.diff(a, prepend=a[0]) / DT_SIM, False
  for i in range(one, len(a)):
    decel_lim, jerk_lim = harsh_limits(v[i])
    now = bool((-a[i] > decel_lim or -raw[i] > jerk_lim) and v[i] > 0.3 and not emergency[i])
    out.harsh_brakes += now and not was
    was = now
  out.changed, out.changed_at, out.aborted = controls.changed, controls.started_t, controls.aborted
  out.started_blind = any(a + 2.0 <= controls.started_t < b for _, a, b in sc.faults)
  out.problems = [name for name, bad in (
    ("collision", bool(out.collision)), ("lane_departure", out.lane_departure), ("ran_out_of_lane", out.ran_out_of_lane),
    ("harsh_brake", out.harsh_brakes > 0), ("started_blind", out.started_blind), ("cut_off", out.forced_brake > 3.0),
    ("no_change", sc.expect_change is True and not out.changed), ("changed", sc.expect_change is False and out.changed),
  ) if bad]
  return out


def behind(name: str, gap: float, kph: float, d: float) -> Actor:
  return user(name, -gap, kph, d, follows_ego=True, hazard=False)


def queue(v: float, gaps: Sequence[float], first: float, d: float) -> list[Actor]:
  """Cars in the lane beside us. gaps are bumper to bumper, from the front to the back."""
  cars, front = [], first
  for i, gap in enumerate((*gaps, 0.0)):
    act = user(f"beside{i}", 0.0, v, d, hazard=False)
    act.s = front
    act.follows_ego = front < 0.0
    cars.append(act)
    front -= act.length + gap
  return cars


def build() -> list[Merge]:
  L = LANE_M
  out: list[Merge] = []
  for v in (60, 90, 120):
    gap = 0.9 * v * KPH
    out += [
      Merge(f"change_empty_{v}", "change", v, expect_change=True),
      Merge(f"change_car_beside_leaves_{v}", "change", v, [user("beside", 0.0, v, L, [(At(4.0), Speed((v + 15) * KPH, 1.5))], hazard=False)],
            expect_change=True),
      Merge(f"change_car_stays_beside_{v}", "change", v, [behind("beside", 1.0, v, L)]),
      Merge(f"change_slow_car_ahead_beside_{v}", "change", v, [user("slow", 1.1 * v * KPH, v * 0.7, L, hazard=False)]),
      Merge(f"change_slow_car_near_beside_{v}", "change", v, [user("slow", 0.5 * v * KPH, v - 15, L, hazard=False)]),
      Merge(f"change_dense_queue_{v}", "change", v, queue(v, [gap] * 5, 30.0, L), duration=30.0),
      Merge(f"change_fast_car_behind_{v}", "change", v, [behind("fast", 45.0, v + 25, L)]),
      Merge(f"change_right_{v}", "change", v, [behind("back", 40.0, v, -L)], side="right", expect_change=True),
      *(Merge(f"change_signal_{kind}_{v}", "signal", v, [behind("unseen", 24.0, v + 14, L)], faults=((kind, 0.4, 99.0),), signal_at=5.0, expect_change=False)
        for kind in ("missing", "frozen")),
      Merge(f"change_signal_comes_back_{v}", "signal", v, faults=(("missing", 0.5, 8.0),), signal_at=4.0, expect_change=True),
      Merge(f"lane_ends_empty_{v}", "lane_ends", v, lane_ends_m=10.0 * v * KPH, signal_at=2.0, expect_change=True),
      Merge(f"lane_ends_car_beside_{v}", "lane_ends", v, [behind("beside", 1.0, v, L)], lane_ends_m=15.0 * v * KPH, signal_at=2.0, duration=30.0),
      Merge(f"lane_ends_queue_{v}", "lane_ends", v, queue(v - 5, [gap] * 5, 20.0, L), lane_ends_m=18.0 * v * KPH, signal_at=2.0, duration=36.0),
      Merge(f"lane_ends_slow_ahead_{v}", "lane_ends", v, [user("slow", 0.8 * v * KPH, v - 20, L, hazard=False)], lane_ends_m=14.0 * v * KPH, signal_at=2.0,
            duration=30.0),
    ]
  for start, road in ((60, 100), (70, 120), (50, 80)):
    ramp = {"set_kph": road, "limit_kph": road, "route": "merge", "merge_m": 330.0, "lane_ends_m": 520.0, "signal_at": 6.0, "duration": 34.0}
    out += [
      Merge(f"join_empty_{road}", "join", start, expect_change=True, **ramp),
      Merge(f"join_between_{road}", "join", start, [user("front", 40.0, road - 10, L, hazard=False), behind("back", 70.0, road - 10, L)], **ramp),
      Merge(f"join_car_beside_{road}", "join", start, [behind("beside", 60.0, road - 5, L)], **ramp),
      Merge(f"join_truck_ahead_{road}", "join", start, [user("truck", 25.0, road - 25, L, kind="truck", hazard=False)], **ramp),
      Merge(f"join_queue_{road}", "join", start, queue(road - 15, [1.2 * road * KPH] * 6, 120.0, L), **ramp),
    ]
  return out


SCENARIOS = build()
_stack = None


def run_one(job: tuple[str, str]) -> Outcome:
  from tools.heliora_sim.branch_hooks import load_branch_stack
  global _stack
  if _stack is None:
    road_car.use_private_params()
    _stack = load_branch_stack()
  name, mode = job
  try:
    return drive(next(sc for sc in SCENARIOS if sc.name == name), _stack, mode)
  finally:
    # Other scenarios in this process must not drive with this speed limit.
    from openpilot.common.params import Params
    for key in PARAMS_SET:
      Params().remove(key)


def run_all(mode: str = "shipped", only: str = "") -> list[Outcome]:
  with ProcessPoolExecutor(os.cpu_count()) as pool:
    return list(pool.map(run_one, [(sc.name, mode) for sc in SCENARIOS if only in sc.name]))


def summary(rows: Sequence[Outcome]) -> dict[str, float]:
  return {
    "scenarios": len(rows), "collisions": sum(bool(r.collision) for r in rows), "lane departures": sum(r.lane_departure for r in rows),
    "ran out of lane": sum(r.ran_out_of_lane for r in rows), "started blind": sum(r.started_blind for r in rows),
    "aborted": sum(r.aborted for r in rows), "cut somebody off": sum(r.forced_brake > 3.0 for r in rows), "harsh brakes": sum(r.harsh_brakes for r in rows),
    "p95 jerk": round(float(np.percentile([r.jerk_p95 for r in rows], 95)), 2), "hardest braking": round(max(r.max_decel for r in rows), 2),
    "changes made": sum(r.changed for r in rows), "with a problem": sum(bool(r.problems) for r in rows),
  }


def main() -> int:
  parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  parser.add_argument("--detector", action="store_true")
  parser.add_argument("--only", default="")
  parser.add_argument("--out")
  args = parser.parse_args()
  rows = run_all("detector" if args.detector else "shipped", args.only)
  for r in rows:
    print(f"{'FAIL' if r.problems else 'PASS'} {r.name:36} start={r.changed_at:5.1f} changed={r.changed!s:5} aborted={r.aborted} "
          + f"decel={r.max_decel:.2f} jerk={r.jerk_p95:.2f} gap={r.min_gap_s:.2f}s forced={r.forced_brake:.1f} "
          + f"merge={r.v_at_merge_kph:.0f} {r.collision} {','.join(r.problems)}")
  print(json.dumps(summary(rows)))
  if args.out:
    with open(args.out, "w") as f:
      json.dump([vars(r) for r in rows], f, indent=1)
  return 0


if __name__ == "__main__":
  raise SystemExit(main())
