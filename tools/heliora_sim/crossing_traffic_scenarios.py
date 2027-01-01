#!/usr/bin/env python3
"""Crossing traffic suite: the car's tracker, planner, LongControl and plant at turns and junctions, seen from above.

Other vehicles never brake for us. They are projected into the detector's three views, five looks a second in total, and
found as often as the detector finds them on recorded public drives (PandaSet). What it finds goes through the car's own
distance estimate and tracker. ``--off`` drives without the crossing traffic rule, as before.

  python tools/heliora_sim/crossing_traffic_scenarios.py [--off] [--json out.json]
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
from collections import deque
from dataclasses import dataclass, field
from multiprocessing import Pool
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
  sys.path.insert(0, str(REPO_ROOT))

from tools.heliora_sim.physics import DT_SIM, TeslaModelYPlant, make_straight_road

KPH = 1.0 / 3.6
SEEDS = (1, 2, 3, 4)
AT_M = 90.0  # where our path enters the junction
LANE_M = 3.65
LOOK_EVERY = 4  # planner cycles, 5 looks a second
LATENCY_FRAMES = 5  # 0.25 s from exposure to planner
CAMERA_TO_FRONT_M = 1.52
HALF_LENGTH_M, HALF_WIDTH_M, CAR_HEIGHT_M = 2.4, 0.96, 1.6
CAMERA_HEIGHT_M = 1.25
MIN_SHARE = 0.5  # of the vehicle inside the picture, to be found
# Distance and share of vehicles found at 0.55 certainty or more, on 26 recorded drives
RECALL = {
  "far": ([8, 15, 45, 60, 80, 100, 110], [0.5, 0.88, 0.90, 0.80, 0.65, 0.5, 0.0]),
  "near": ([5, 10, 30, 45, 60, 80, 100], [0.9, 0.97, 0.92, 0.75, 0.55, 0.3, 0.1]),
  "wide": ([3, 10, 15, 20, 30, 45, 60], [0.72, 0.78, 0.70, 0.55, 0.30, 0.08, 0.0]),
}


@dataclass
class Other:
  """Drives straight on and passes ``(x, y)`` at ``t``. x is ahead and y to the right of where we enter the junction."""
  x: float
  y: float
  heading_deg: float  # 0 drives our way, 90 to the right
  kph: float
  t: float = 0.0

  def at(self, t: float) -> tuple[np.ndarray, float]:
    h = math.radians(self.heading_deg)
    return np.array([AT_M + self.x, self.y]) + self.kph * KPH * (t - self.t) * np.array([math.cos(h), math.sin(h)]), h


@dataclass
class JunctionScene:
  name: str
  kind: str  # "wait", "drive on", or "out of sight": the cameras see them too late or never, so the driver has to judge
  kph: float
  way: str = ""  # left, right or straight on
  radius: float = 11.0
  others: list[Other] = field(default_factory=list)
  indicator: bool = True
  light: int = 0
  duration_s: float = 22.0


def arrival_t(kph: float, turn: bool) -> float:
  """About when we reach the junction if nobody is in the way."""
  return AT_M / (kph * KPH) + (1.5 if turn else 0.0)


def build_scenes() -> list[JunctionScene]:
  scenes = []
  oncoming_y, far_lane_x = -LANE_M, LANE_M * 1.5
  for kph in (40, 60):
    for late in (0.0, 1.5):
      t = arrival_t(40, True) + 1.0 + late
      scenes.append(JunctionScene(f"left_oncoming_{kph}_{late:.0f}s", "wait", 40, "left", others=[Other(8.0, oncoming_y, 180, kph, t)]))
  t = arrival_t(40, True)
  scenes += [
    JunctionScene("left_oncoming_green_50", "wait", 40, "left", others=[Other(8.0, oncoming_y, 180, 50, t + 1.5)], light=3),
    JunctionScene("left_oncoming_row_50", "wait", 40, "left", others=[Other(8.0, oncoming_y, 180, 50, t + d) for d in (0.5, 2.5, 4.5)]),
    JunctionScene("side_road_right_40", "out of sight", 30, "right", 7.0, others=[Other(0.5 * LANE_M, 0.0, 90, 40, arrival_t(30, True) + 1.0)]),
    JunctionScene("side_road_left_40", "out of sight", 30, "left", others=[Other(0.5 * LANE_M, 0.0, 90, 40, arrival_t(30, True) + 0.7)]),
    JunctionScene("side_road_left_far_lane_40", "out of sight", 30, "left", others=[Other(far_lane_x, 0.0, -90, 40, arrival_t(30, True) + 1.5)]),
  ]
  for kph, from_left in ((20, True), (30, True), (20, False), (30, False)):
    x, heading = (0.5 * LANE_M, 90) if from_left else (far_lane_x, -90)
    scenes.append(JunctionScene(f"straight_{'left' if from_left else 'right'}_{kph}", "wait" if kph < 30 else "out of sight", 40, others=[
      Other(x, 0.0, heading, kph, arrival_t(40, False) + x / (40 * KPH))]))

  # Nobody in the way
  rng = np.random.default_rng(5)
  parked = [Other(x + rng.uniform(-0.5, 0.5), y, h, 0.0) for x in np.arange(-70.0, 60.0, 7.0) if abs(x - 5) > 14
            for y, h in ((-2.0 * LANE_M, 180), (0.85 * LANE_M, 0))]
  scenes += [
    JunctionScene("left_empty", "drive on", 40, "left"),
    JunctionScene("left_empty_parked_cars", "drive on", 40, "left", others=parked),
    JunctionScene("left_oncoming_passed", "drive on", 40, "left", others=[Other(8.0, oncoming_y, 180, 50, t - 3.5)]),
    JunctionScene("right_oncoming_50", "drive on", 40, "right", 7.0, others=[Other(8.0, oncoming_y, 180, 50, t + 1.0)]),
    JunctionScene("straight_oncoming_60", "drive on", 50, others=[Other(0.0, oncoming_y, 180, 60, 5.0 + d) for d in (0.0, 1.5, 4.0)]),
    JunctionScene("straight_parked_cars", "drive on", 40, others=parked),
    JunctionScene("straight_waiting_at_side", "drive on", 50, others=[Other(1.0, 6.5, -90, 0.0), Other(3.0, -9.0, 90, 0.0)]),
    JunctionScene("straight_crossed_before_us", "drive on", 40, others=[Other(1.8, 0.0, 90, 35, arrival_t(40, False) - 4.0)]),
    JunctionScene("lane_change_oncoming_80", "drive on", 80, others=[Other(0.0, 2 * oncoming_y, 180, 80, d) for d in (2.0, 4.0, 6.0)]),
    JunctionScene("straight_lead_and_neighbour", "drive on", 50, others=[Other(0.0, 0.0, 0, 50, 4.5), Other(0.0, LANE_M, 0, 60, 6.0)]),
  ]
  return scenes


class Way:
  """Our path from above: straight, then a quarter circle, then straight again. Distances are those of the front bumper."""

  def __init__(self, scene: JunctionScene):
    side = {"left": -1.0, "right": 1.0}.get(scene.way, 0.0)
    straight = np.column_stack([np.arange(0.0, AT_M + (0.0 if side else 400.0), 0.25), np.zeros(round((AT_M + (0.0 if side else 400.0)) / 0.25))])
    if side:
      a = np.arange(0.0, math.pi / 2, 0.25 / scene.radius)
      bend = np.column_stack([AT_M + scene.radius * np.sin(a), side * scene.radius * (1.0 - np.cos(a))])
      away = np.arange(0.25, 60.0, 0.25)
      straight = np.concatenate([straight, bend, np.column_stack([np.full(len(away), AT_M + scene.radius), side * (scene.radius + away)])])
    self.points = straight
    self.s = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(straight, axis=0), axis=1))])
    self.turning, self.radius, self.side = bool(side), scene.radius, side
    self.end = AT_M + scene.radius * math.pi / 2

  def at(self, s: float) -> tuple[np.ndarray, float]:
    p = np.array([np.interp(s, self.s, self.points[:, i]) for i in range(2)])
    q = np.array([np.interp(s + 0.5, self.s, self.points[:, i]) for i in range(2)])
    return p, math.atan2(*(q - p)[::-1])

  def speed(self, s: float, v0: float) -> float:
    """That the driving model would choose: 2 m/s^2 sideways, and 1.2 m/s^2 of braking before the bend."""
    if not self.turning or s > self.end:
      return v0
    return min(v0, math.sqrt(2.0 * self.radius + 2.0 * 1.2 * max(0.0, AT_M - s)))


def turned(points: np.ndarray, a: float) -> np.ndarray:
  return points @ np.array([[math.cos(a), math.sin(a)], [-math.sin(a), math.cos(a)]])


class Camera:
  """The detector without its network: boxes of the other vehicles in the picture, found as often as on recorded drives."""

  def __init__(self, seed: int):
    from openpilot.common.transformations.camera import DEVICE_CAMERAS
    from openpilot.selfdrive.controls.lib.heliora_detector.geometry import RoadCamera
    from openpilot.selfdrive.controls.lib.heliora_detector.tracker import ObjectTracker
    cams = DEVICE_CAMERAS[("mici", "os04c10")]
    self.cameras = {name: RoadCamera(config, (0.0, 0.0, 0.0), CAMERA_HEIGHT_M) for name, config in (("road", cams.narrow_road), ("wideRoad", cams.wide_road))}
    self.tracker, self.rng, self.looks = ObjectTracker(), np.random.default_rng(seed + 77), 0
    self.height = {}  # each car differs, and the detector assumes an average one
    self.messages: deque = deque([None] * LATENCY_FRAMES)

  def step(self, cycle: int, position: np.ndarray, heading: float, others: list[tuple[np.ndarray, float]], v_ego: float):
    self.messages.append(self._look(position, heading, others, v_ego) if cycle % LOOK_EVERY == 0 else None)
    return self.messages.popleft()

  def _look(self, position, heading, others, v_ego):
    from openpilot.cereal import messaging
    from openpilot.selfdrive.controls.lib.heliora_detector.views import VIEW_H, VIEW_W, WIDE, cut_off, view_for_turn
    from openpilot.selfdrive.controls.lib.heliora_detector.yolox import Detection
    view = view_for_turn(self.looks, v_ego)
    self.looks += 1
    camera = self.cameras[view.camera]
    nod = self.rng.normal(0.0, 0.003)
    boxes = []
    for i, (p, h) in enumerate(others):
      half = np.array([HALF_LENGTH_M, HALF_WIDTH_M])
      corners = turned(np.array([[a, b] for a in (-1, 1) for b in (-1, 1)]) * half, h) + p
      seen = turned(corners - position, -heading)
      if (seen[:, 0] < 0.8).any():
        continue
      tall = self.height.setdefault(i, CAR_HEIGHT_M * self.rng.normal(1.0, 0.08))
      u = VIEW_W / 2 + view.focal * seen[:, 1] / seen[:, 0]
      # The wheels stand on the road about a meter inside the corners
      low = view.rows_above_horizon + view.focal * (CAMERA_HEIGHT_M / (seen[:, 0].min() + 0.8) + nod)
      high = view.rows_above_horizon + view.focal * ((CAMERA_HEIGHT_M - tall) / (seen[:, 0].min() + 1.0) + nod)
      boxes.append((float(np.hypot(*(p - position))), (u.min(), high, u.max(), low)))
    found, covered = [], []
    for d, (x1, y1, x2, y2) in sorted(boxes):
      inside = (min(x2, VIEW_W) - max(x1, 0.0)) / (x2 - x1)
      hidden = max((min(x2, b) - max(x1, a) for a, b in covered), default=0.0) / (x2 - x1)
      covered.append((x1, x2))
      if inside < MIN_SHARE or hidden > 0.5 or self.rng.random() > np.interp(d, *RECALL[view.name]) * (1.0 if inside > 0.95 else 0.85):
        continue
      box = np.array([max(x1, 0.0), max(y1, 0.0), min(x2, VIEW_W), min(y2, VIEW_H)]) + self.rng.normal(0.0, 1.0, 4) * max(1.0, 0.02 * (x2 - x1))
      det = Detection("vehicle", float(self.rng.uniform(0.56, 0.9)), tuple(box), 2)
      if cut_off(view, det.box):
        continue
      step = camera.config.focal_length / view.focal
      frame = (box - np.tile([VIEW_W / 2, view.rows_above_horizon], 2)) * step + np.tile(camera.horizon, 2)
      found.append((det, camera.locate(det, tuple(frame))))
    tracks = self.tracker.update(found, LOOK_EVERY * 0.05, v_ego, view.name)
    msg = messaging.new_message("helioraObjectTracks").helioraObjectTracks
    msg.available = True
    msg.frameAgeMs = 150.0
    msg.tracks = [{"trackId": t.track_id, "class": t.cls, "dRel": float(t.d_rel), "yRel": float(t.y_rel), "vLead": float(t.v_lead), "vLat": float(t.v_lat),
                   "dRelStd": float(t.d_rel_std), "yRelStd": float(t.y_rel_std), "prob": float(t.prob),
                   "sourceCamera": WIDE.camera if t.view == WIDE.name else "road"} for t in tracks]
    return msg


def apart(a: tuple[np.ndarray, float], b: tuple[np.ndarray, float]) -> float:
  """Between the outlines of two cars, 0 when they touch."""
  def outline(p, h):
    x, y = np.linspace(-1, 1, 9), np.linspace(-1, 1, 5)
    edge = np.concatenate([np.column_stack([x, np.full(9, s)]) for s in (-1, 1)] + [np.column_stack([np.full(5, s), y]) for s in (-1, 1)])
    return turned(edge * [HALF_LENGTH_M, HALF_WIDTH_M], h) + p

  def outside(points, p, h):
    q = np.abs(turned(points - p, -h)) - [HALF_LENGTH_M, HALF_WIDTH_M]
    return float(np.linalg.norm(np.maximum(q, 0.0), axis=1).min())
  return min(outside(outline(*a), *b), outside(outline(*b), *a))


def run_scene(scene: JunctionScene, stack, seed: int = 1, enabled: bool = True, speed_factor: float | None = None) -> dict:
  from openpilot.cereal import log
  from opendbc.car.structs import car
  from openpilot.common.params import Params
  from openpilot.selfdrive.controls.lib.longcontrol import LongCtrlState
  from openpilot.selfdrive.controls.lib.longitudinal_planner import LongitudinalPlanner
  from openpilot.selfdrive.modeld.constants import ModelConstants
  from openpilot.selfdrive.test.driving_chain import FakeSM

  rng = np.random.default_rng(seed)
  v0 = scene.kph * KPH
  shift = rng.uniform(-0.3, 0.3)  # s
  road, way, camera = make_straight_road(3000.0), Way(scene), Camera(seed)
  plant = TeslaModelYPlant(initial_v=v0)
  Params().put("HelioraDASTrafficLight", scene.light, block=True)
  stack.LoC.reset()
  stack.LoC.last_output_accel = 0.0
  planner = LongitudinalPlanner(stack.CP, init_v=v0)
  if not enabled:
    planner.crossing_traffic.update = lambda *_args, **_kwargs: (math.inf, False)
  tracks, tracks_t = None, 0
  a_target, should_stop, heading_before = 0.0, False, 0.0
  speeds, accels, jerks, lost = [], [], [], 0.0
  gap, hit, held_at, free_s, free_v = math.inf, False, None, 0.0, v0
  for step in range(round(scene.duration_s / DT_SIM)):
    t, ego = step * DT_SIM, plant.state
    front, heading = way.at(ego.s)
    center = (way.at(max(0.0, ego.s - HALF_LENGTH_M))[0], way.at(max(0.0, ego.s - HALF_LENGTH_M))[1])
    others = [o.at(t - shift) for o in scene.others]
    if step % 5 == 0:
      for other in others:
        d = apart(center, other)
        gap, hit = min(gap, d), hit or d <= 0.0
      if hit:
        break
      now = round((t + 100.0) * 1e9)
      eye = front - CAMERA_TO_FRONT_M * np.array([math.cos(heading), math.sin(heading)])
      look = camera.step(step // 5, eye, heading, others, ego.v)
      if look is not None:
        tracks, tracks_t = look, now - 100_000_000
      wanted = way.speed(ego.s, v0)
      model = log.ModelDataV2()
      times = np.array(ModelConstants.T_IDXS)
      ahead = ego.s + np.clip(max(ego.v, 2.0 if way.turning else 0.0) * times, 0.0, 60.0)
      points = turned(np.array([way.at(s)[0] for s in ahead]) - eye, -heading)
      model.position.x, model.position.y, model.position.t = points[:, 0].tolist(), points[:, 1].tolist(), times.tolist()
      model.velocity.x = [float(ego.v)] * len(times)
      model.orientationRate.z = [(heading - heading_before) / 0.05] * len(times)
      heading_before = heading
      model.action.desiredAcceleration = float(np.clip(1.0 * (wanted - ego.v), -2.0, 1.2))
      for m in model.init("leadsV3", 3):
        m.t = ModelConstants.LEAD_T_IDXS
        m.x, m.v, m.a = [200.0] * 6, [float(ego.v)] * 6, [0.0] * 6
      sm = FakeSM()
      sm.set("modelV2", model, now)
      side = "left" if scene.name.startswith("lane_change") else scene.way
      on = scene.indicator and AT_M - 45.0 < ego.s < way.end
      sm.set("carState", car.CarState(vEgo=float(ego.v), aEgo=float(ego.a), standstill=ego.v < 0.01, vCruise=scene.kph, gearShifter="drive",
                                      leftBlinker=on and side == "left", rightBlinker=on and side == "right"), now)
      sm.set("radarState", log.RadarState(), now)
      sm.set("controlsState", log.ControlsState(longControlState=LongCtrlState.pid), now)
      sm.set("selfdriveState", log.SelfdriveState(enabled=True, active=True, personality="standard"), now)
      sm.set("vehicleParameters", log.VehicleParameters(), now)
      if tracks is not None:
        sm.set("helioraObjectTracks", tracks, tracks_t)
      planner.update(sm)
      a_target, should_stop = float(planner.output_a_target), bool(planner.output_should_stop)
      if ego.v < 0.1 and held_at is None:
        held_at = AT_M - ego.s
      # The same drive without anybody else, to see what the others cost
      free_v = min(free_v + 0.05 * 1.2, max(way.speed(free_s, v0), free_v - 0.05 * 2.0))
      free_s += 0.05 * free_v
      if ego.s < way.end:
        lost = max(lost, wanted - ego.v)
    CS = stack.car_structs.CarState.new_message(vEgo=float(ego.v), aEgo=float(ego.a), standstill=ego.v < 0.1)
    limits = stack.CI.get_pid_accel_limits(stack.CP, ego.v, v0)
    plant.step(0.0, float(stack.LoC.update(True, CS, a_target, should_stop, limits)), road)
    if ego.v > 0.05:
      speeds.append(ego.v)
      accels.append(ego.a)
      jerks.append(ego.long_jerk)
  return {
    "scenario": scene.name, "kind": scene.kind, "seed": seed, "collision": hit, "gap_m": round(gap, 2) if scene.others else None,
    "stopped_before_m": round(held_at, 1) if held_at is not None else None,
    "held": bool(planner.crossing_traffic.holding), "lost_kph": round(lost / KPH, 1),
    "hardest_mps2": round(min(accels), 2), "p95_jerk_mps3": round(float(np.percentile(np.abs(jerks), 95)), 2),
  }


_stack = None


def _job(job: tuple[int, int, bool]) -> dict:
  global _stack
  index, seed, enabled = job
  if _stack is None:
    from tools.heliora_sim.branch_hooks import load_branch_stack
    from tools.heliora_sim.car_planner import use_car_planner
    _stack = load_branch_stack()
    use_car_planner(_stack)
  return run_scene(build_scenes()[index], _stack, seed, enabled)


def main() -> int:
  parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  parser.add_argument("--off", action="store_true", help="drive without the crossing traffic rule, as before")
  parser.add_argument("--json", default="")
  parser.add_argument("--seeds", type=int, default=len(SEEDS))
  parser.add_argument("--workers", type=int, default=os.cpu_count() or 1)
  parser.add_argument("--only", default="", help="scenarios with this in their name")
  args = parser.parse_args()
  scenes = build_scenes()
  picked = [i for i, s in enumerate(scenes) if args.only in s.name]
  with Pool(args.workers) as pool:
    rows = pool.map(_job, [(i, seed, not args.off) for i in picked for seed in range(1, args.seeds + 1)], chunksize=1)
  print(f"{'of ' + str(args.seeds) + ' runs each':<30}{'collisions':>11}{'stops':>7}{'gap m':>7}{'lost km/h':>11}{'hardest m/s2':>14}{'p95 jerk':>10}")
  for scene in (scenes[i] for i in picked):
    runs = [r for r in rows if r["scenario"] == scene.name]
    gap = f"{min(r['gap_m'] for r in runs):.1f}" if scene.others else "-"
    counts = f"{scene.name:<30}{sum(r['collision'] for r in runs):>11}{sum(r['stopped_before_m'] is not None for r in runs):>7}{gap:>7}"
    print(f"{counts}{max(r['lost_kph'] for r in runs):>11.1f}{min(r['hardest_mps2'] for r in runs):>14.2f}{max(r['p95_jerk_mps3'] for r in runs):>10.2f}")
  for kind in ("wait", "drive on", "out of sight"):
    runs = [r for r in rows if r["kind"] == kind]
    print(f"{kind}: {sum(r['collision'] for r in runs)} collisions and {sum(r['stopped_before_m'] is not None for r in runs)} stops in {len(runs)} runs")
  if args.json:
    Path(args.json).write_text(json.dumps(rows, indent=2))
  return 0


if __name__ == "__main__":
  raise SystemExit(main())
