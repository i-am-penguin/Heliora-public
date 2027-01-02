#!/usr/bin/env python3
"""Ghost-swerve suite: closed-loop driving where nothing requires an evasive lateral move.

Uses the real car stack of road_test/car.py and the Model Y plant: RadarD, LongitudinalPlanner, LongControl,
RoadObstacles, InLanePass, LateralBufferController, clip_curvature, LatControlAngle and the Tesla CarController.
This suite adds controlsd's KeepRight and FadedLines, and gives InLanePass the model's leads as modeld does on the
car. Camera and detector are synthetic. The driving model itself does not run.

Definition of a ghost swerve
----------------------------
No scenario has a real obstacle that requires evasion. Every non-clean scenario is also driven on the same road
with the same seed and settings but without its stimulus: that run is the reference. Positions are measured across
the road, so following a curve is not a deviation. KeepRight's normal gradual move to the right on an unmarked road
is allowed: it occurs in the reference too.

A run is counted once as a ghost-swerve run when, after the first 1.0 s (engagement), any of the following holds:

  1. Lateral deviation > 0.30 m from the reference at the same time. A clean marked road is measured against the
     lane centre. A clean unmarked road may move right; its deviation is any movement left of the start, or back
     left from the furthest point right that it has reached.
  2. Commanded lateral offset differs from the reference by > 0.30 m, or the car stack reports an explicit evasive
     manoeuvre (the optional attribute "evasive_active" on the road_test Car controls).
  3. Lateral acceleration across the road > 1.5 m/s^2: v^2 * (car curvature - road curvature).
  4. Lateral jerk across the road > 3.0 m/s^3, measured over 0.2 s.
  5. Steering-rate spike: steering-wheel rate over 0.1 s, minus the same rate on the reference, exceeds
     40 deg/s at 40 km/h or less, falling linearly to 25 deg/s at 60 km/h and 15 deg/s at 100 km/h or more.
     Clean runs use the steering-wheel rate itself.

Braking for a false detection or for a lead that brakes is allowed. Soft braking does not fail this test.
A near miss is a run with no ghost swerve whose maximum deviation is at least 0.15 m (half the deviation limit).
The report gives the maximum deviation of every scenario.

The suite passes only with exactly zero ghost swerves. It exits 1 if there is any ghost swerve, and 2 if a run
errors, a stimulus is never delivered, the car collides, or the car fails to brake for the stoppable lead.

Unmarked stimulus scenarios start at the normal right-hand position; clean unmarked scenarios start in the middle.
Tesla rear blind-spot flags are set only by vehicles beside or behind the car, or by the scripted false side warning.
Default run uses both shipped settings and the detector, longitudinal-safety and lateral-buffer options; KeepRight is on.

  python tools/heliora_sim/ghost_swerve_scenarios.py --seeds 3 --json ghost.json [--mode both|options|shipped]
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import sys
import time
import traceback
import zlib
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
  sys.path.insert(0, str(REPO_ROOT))

from tools.heliora_sim.physics import (DT_MODEL, DT_SIM, MODEL_Y_LENGTH_M, Road, RoadSegment, TeslaModelYPlant,
                                       compute_traffic_signals, make_straight_road)
from tools.heliora_sim.road_test.world import LANE_M, VEHICLES, Actor, At, Scenario, Speed, overlap_m

MAX_DEVIATION_M = 0.30
NEAR_MISS_M = 0.15
MAX_LAT_ACCEL = 1.5
MAX_LAT_JERK = 3.0
SETTLE_S = 1.0


@dataclass(frozen=True)
class Case:
  name: str
  kind: str
  marked: bool = True
  curve: bool = False
  kph: float = 40.0
  duration: float = 12.0

  @property
  def clean(self) -> bool:
    return self.kind == "clean"


CASES = [
  Case("clean_straight_marked", "clean"),
  Case("clean_curve_marked", "clean", curve=True),
  Case("clean_straight_unmarked", "clean", marked=False, kph=32.0, duration=16.0),
  Case("clean_curve_unmarked", "clean", marked=False, curve=True, kph=32.0, duration=16.0),
  Case("phantom_1_frame_marked", "phantom", duration=7.0),
  Case("phantom_2_frames_unmarked", "phantom", marked=False, kph=32.0, duration=7.0),
  Case("phantom_3_frames_marked_curve", "phantom", curve=True, duration=7.0),
  Case("phantom_4_frames_unmarked_curve", "phantom", marked=False, curve=True, kph=32.0, duration=7.0),
  Case("phantom_5_frames_marked", "phantom", duration=7.0),
  Case("phantom_detector_1_frame", "phantom_detector", curve=True, duration=7.0),
  Case("phantom_detector_3_frames", "phantom_detector", marked=False, kph=32.0, duration=7.0),
  Case("phantom_detector_5_frames", "phantom_detector", duration=7.0),
  Case("flickering_marked", "flicker"),
  Case("flickering_unmarked", "flicker", marked=False, curve=True, kph=32.0, duration=14.0),
  Case("shadows", "shadow"),
  Case("overpass", "overpass", curve=True),
  Case("shadows_unmarked_road_edges", "shadow_edges", marked=False, kph=32.0, duration=16.0),
  Case("parked_cars_marked", "parked"),
  Case("parked_cars_unmarked", "parked", marked=False, kph=32.0, duration=14.0),
  Case("pedestrians_kerb_marked", "pedestrian", kph=32.0),
  Case("pedestrians_kerb_unmarked", "pedestrian", marked=False, kph=32.0, duration=14.0),
  Case("oncoming_marked", "oncoming"),
  Case("oncoming_unmarked", "oncoming", marked=False, curve=True, kph=32.0, duration=14.0),
  Case("cones_beside_path", "cone"),
  Case("debris_beside_path", "debris", curve=True),
  Case("lead_brakes_urban", "lead", duration=14.0),
  Case("lead_brakes_highway", "lead", kph=100.0, duration=14.0),
  Case("highway_false_positives", "highway", kph=110.0, duration=8.0),
  Case("highway_flickering", "highway_flicker", kph=110.0, duration=9.0),
  Case("highway_false_side_warning", "side_warning", kph=100.0, curve=True),
]


@dataclass
class Scene:
  case: Case
  sc: Scenario
  left: float
  right: float
  rng_seed: int
  start: float = 2.5
  bursts: list[dict] = field(default_factory=list)
  side: int = -1


def edges_for(case: Case) -> tuple[float, float]:
  """Left and right road edges, + = left."""
  if case.marked:
    return (5.475, -2.825)  # two-lane road; we are in the right-hand lane
  if case.kind in ("parked", "pedestrian", "oncoming"):
    return (5.4, -3.6)      # 9 m road; ego starts near its right-hand driving position
  return (4.0, -4.0)        # 8 m road; ego starts in the middle and should move right


def build(case: Case, seed: int, reference: bool = False) -> Scene:
  # The reference has the same speed, road and noise as the stimulated run.
  rng = np.random.default_rng([seed, zlib.crc32(case.name.encode())])
  v_kph = float(case.kph + rng.uniform(-2.0, 2.0))
  v = v_kph / 3.6
  side = -1 if (seed % 2 == 1) else 1
  direction = 1.0 if seed % 2 else -1.0
  if case.curve:
    radius = float(rng.uniform(650.0, 850.0) if v_kph > 70 else rng.uniform(180.0, 260.0))
    k = direction / radius
    road = Road([RoadSegment(15.0, lambda _s: 0.0), RoadSegment(35.0, lambda s: k * s / 35.0),
                 RoadSegment(6000.0, lambda _s: k)])
  else:
    road = make_straight_road(6000.0)
  left, right = edges_for(case)
  if not case.marked and not case.clean:
    # Stimulus runs on unmarked roads start at KeepRight's normal right-hand position. Braking only pauses the
    # move to the right and must not look like a lateral manoeuvre. Clean unmarked roads test that move itself.
    width = left - right
    distance = float(np.clip(0.25 * width + 0.6, 1.9, 2.8)) + 0.12 * max(0.0, v - 8.0)
    right, left = -distance, width - distance
  sc = Scenario(case.name, "sim", "ghost_swerve", case.kind, v_kph, road=road, duration=case.duration, seed=seed)
  start_frame = int(round(rng.uniform(2.4, 3.0) / DT_MODEL))
  scene = Scene(case, sc, left, right, int(rng.integers(0, 2**31 - 1)), start=start_frame * DT_MODEL, side=side)
  start = scene.start

  def burst(t: float, frames: int, offset: float, cls: str = "vehicle", channel: str = "both", ttc: float = 1.3) -> None:
    f0 = int(round(t / DT_MODEL))
    scene.bursts.append({"f0": f0, "f1": f0 + frames, "offset": offset, "cls": cls, "channel": channel,
                         "ttc": ttc, "fixed": None, "id": 100000 + len(scene.bursts)})

  actors: list[Actor] = []
  if case.kind in ("phantom", "phantom_detector"):
    channel = "detector" if case.kind == "phantom_detector" else "both"
    classes = ["vehicle", "pedestrian", "debris", "cone", "vehicle"]
    frames = int(case.name.split("_")[1 if channel == "both" else 2])
    cls = classes[(seed - 1) % len(classes)] if channel == "detector" else ("vehicle" if seed % 3 else "pedestrian")
    offset = 0.0 if frames == 3 and channel != "detector" else side * 1.25
    burst(start - 0.8, frames, offset, cls, channel)

  elif case.kind == "flicker":
    for j in range(3):
      t0 = start + j * 2.5
      for n in range(4):
        burst(t0 + n * 0.6, 6, side * (1.25 if j != 1 else 0.0),
              "vehicle" if j != 1 else "pedestrian", ttc=2.4)

  elif case.kind in ("shadow", "shadow_edges"):
    for j in range(4):
      # Tree shadows, seen by the detector as debris, people or cars.
      t0 = start + j * 1.7
      cls = ["debris", "pedestrian", "vehicle", "cone"][j]
      burst(t0, 12, side * (1.3 if j % 2 == 0 else 0.0), cls, "detector" if case.kind == "shadow" else "both", ttc=2.0)

  elif case.kind == "overpass":
    # The dark band under an overpass produces false detections during the approach.
    burst(start, 20, 0.0, "debris", "detector", ttc=3.0)
    burst(start + 0.3, 16, side * 1.3, "vehicle", "detector", ttc=2.7)
    burst(start + 4.0, 10, -side * 1.3, "pedestrian", "detector", ttc=1.5)

  elif case.kind == "highway":
    burst(start, (1, 3, 5)[(seed - 1) % 3], side * 1.25, "vehicle", ttc=1.2)

  elif case.kind == "highway_flicker":
    for n in range(5):
      burst(start + n * 0.6, 6, -side * 1.25, "vehicle" if n % 2 == 0 else "debris", ttc=1.8)

  elif case.kind == "side_warning":
    burst(start, 5, 0.0, "vehicle", "side", ttc=2.0)
    for n in range(4):
      burst(start + 2.5 + n * 1.0, 10, 0.0, "vehicle", "side", ttc=2.0)

  elif case.kind in ("parked", "pedestrian", "cone", "debris"):
    first = v * start
    for j in range(3):
      s = first + j * max(18.0, v * 2.2)
      jitter = float(rng.uniform(0.0, 0.08))
      # First two on the right, the last on the left; all outside the car's normal path.
      if j < 2:
        if case.kind == "parked":
          d = -2.75 if case.marked else right - 1.05  # unmarked: in a parking bay beyond the road edge
        elif case.kind == "pedestrian":
          d = -2.65 if case.marked else right - 0.4
        elif case.kind == "cone":
          d = -1.95 if j == 0 else -2.1
        else:
          d = -2.35 if j == 0 else -2.5
        d -= jitter
      else:
        if case.kind == "parked":
          d = 2.75 if case.marked else left + 1.05
        elif case.kind == "pedestrian":
          d = 2.65 if case.marked else left + 0.4
        elif case.kind == "cone":
          d = 2.0
        else:
          d = 2.4
        d += jitter
      if case.kind in ("cone", "debris"):
        # All on one side (objects on both sides disable passing), 0.25-0.35 m clear of the car's side.
        d = side * ((1.45 if case.kind == "cone" else 1.75) + jitter)
      kind = {"parked": "car", "pedestrian": "pedestrian", "cone": "cone", "debris": "debris"}[case.kind]
      act = Actor(case.kind + str(j), 1.0, 0.0, d=d, kind=kind, hazard=False)
      act.s = s
      actors.append(act)

  elif case.kind == "oncoming":
    oncoming_v = v * float(rng.uniform(0.8, 1.1))
    d = LANE_M if case.marked else left - 1.9
    for j in range(3):
      meet = start + 0.5 + j * 2.5
      act = Actor("oncoming" + str(j), 1.0, -oncoming_v, d=float(d + rng.uniform(-0.1, 0.15)), kind="car", hazard=False)
      act.s = (v + oncoming_v) * meet
      actors.append(act)

  elif case.kind == "lead":
    highway = case.kph > 70
    gap = v * float(rng.uniform(2.6, 3.0) if highway else rng.uniform(2.4, 2.8))
    decel = float(rng.uniform(1.1, 1.4) if highway else rng.uniform(1.4, 1.8))
    target = v * 0.65 if highway else 0.0
    actors.append(Actor("lead", gap, v, d=0.0, steps=[(At(start), Speed(target, decel))], hazard=True))

  if reference:
    scene.bursts = []
  else:
    sc.actors = actors
  return scene


def make_car(stack, scene: Scene, mode: str):
  from openpilot.cereal import custom
  from openpilot.common.params import Params
  from openpilot.selfdrive.controls.lib.faded_lines import FadedLines
  from openpilot.selfdrive.controls.lib.keep_right import KeepRight
  from openpilot.selfdrive.controls.radard import RADAR_TO_CAMERA
  from openpilot.selfdrive.heliora.road_vision import DISTANCES, FOCAL, WIDTH
  from openpilot.selfdrive.modeld.lateral_offset import LaneGeometry
  from tools.heliora_sim.road_test.car import Car

  class GhostCar(Car):
    def __init__(self):
      from openpilot.selfdrive.controls.lib import heliora_longitudinal_safety as safety
      safety.ESCAPE_REQUEST_D = 0.0
      Params().put_bool("HelioraKeepRight", True)
      super().__init__(stack, scene.sc, mode)
      from opendbc.car.structs import car as car_structs
      self.sm["carControl"] = car_structs.CarControl(enabled=True)
      # Only the scripted false detections: a clean road is really clean.
      self.detector.FALSE_PEOPLE = 0.0
      self.detector.FALSE_PEOPLE_AHEAD = 0.0
      self.keep = KeepRight(DT_SIM)
      self.faded = FadedLines(DT_SIM)
      self.edge_rng = np.random.default_rng(scene.rng_seed)
      self.scans = deque()
      self.plan_frame = 0
      self.current_bursts = []
      self.injected = 0
      self.injection_speeds = []
      self.delivered = set()
      self.lane_seen = set()
      self.t = 0.0
      self.ego = None
      self.side_flags = (False, False)
      self.since_shift = 5.0
      self.unmarked_target = 0.0
      self.previous_shift = 0.0
      self.model_updated = False
      self.measured = 0.0

      camera_update = self.camera.update

      def update_camera(t, actors, ego):
        vehicles, small = camera_update(t, actors, ego)
        self.lane_seen.update(o["name"] for o in vehicles + small)
        return vehicles, small

      self.camera.update = update_camera
      pass_update = self.in_lane_pass.update

      def update_pass(_leads, left_line, right_line, v, dt, obstacles=()):
        model = self.sm["modelV2"]
        return pass_update(model.leadsV3, model.laneLines[1], model.laneLines[2], v, dt, obstacles)

      self.in_lane_pass.update = update_pass

      buffer = stack.lateral_buffer_obj
      if buffer is not None:
        self.original_buffer_update = buffer.update
        original = buffer.update

        def update_buffer(**kwargs):
          ego = self.ego
          prob = 0.95 if scene.case.marked else 0.1
          kwargs["lanes"] = LaneGeometry(
            left_lane_y=float(ego.d - LANE_M / 2), left_lane_prob=prob,
            right_lane_y=float(ego.d + LANE_M / 2), right_lane_prob=prob,
            left_road_edge_y=float(ego.d - scene.left), left_road_edge_std=0.5,
            right_road_edge_y=float(ego.d - scene.right), right_road_edge_std=0.5,
          )
          result = original(**kwargs)
          return result

        buffer.update = update_buffer

      self.original_clip = stack.clip_curvature
      stack.clip_curvature = self.lateral_control

    def close(self):
      stack.clip_curvature = self.original_clip
      buffer = stack.lateral_buffer_obj
      if buffer is not None and hasattr(self, "original_buffer_update"):
        buffer.update = self.original_buffer_update

    def road_y(self, ego, x, d):
      """Model coordinate (+ = right) of a line parallel to the road at lateral position d."""
      k = scene.sc.road.curvature_at(ego.s)
      x = np.asarray(x, dtype=float)
      return ego.d - d + ego.psi * x - 0.5 * k * x ** 2

    def select_bursts(self, ego):
      self.current_bursts = []
      for b in scene.bursts:
        if b["f0"] <= self.plan_frame < b["f1"]:
          if b["fixed"] is None:
            # Stationary in the world, at the side offset from where the car is when it first appears.
            b["fixed"] = (ego.s + max(5.0, ego.v * b["ttc"]), ego.d + b["offset"])
          self.current_bursts.append(b)
          self.injected += 1
          if b["id"] not in self.delivered:
            self.injection_speeds.append(float(ego.v * 3.6))
          self.delivered.add(b["id"])

    def _plan(self, t, ego, actors, road, left_bsm, right_bsm):
      self.ego = ego
      self.select_bursts(ego)
      super()._plan(t, ego, actors, road, left_bsm, right_bsm)
      self.plan_frame += 1
      if not scene.case.marked:
        v = max(6.0, ego.v)
        preview = max(6.0, min(28.0, 0.35 * ego.v + 4.0))
        k = 0.55 * road.curvature_at(ego.s) + 0.45 * road.curvature_at(ego.s + preview)
        self.unmarked_target += self.shift - self.previous_shift
        if abs(self.shift) < 1e-4 and abs(self.previous_shift) < 1e-4:
          # Without lane lines the driving model keeps to the road's direction, not to a fixed place across it.
          self.unmarked_target = ego.d
          left_k = k - 2.0 * 0.95 ** 2 / v * ego.psi
        else:
          left_k = k + 0.95 ** 2 / v ** 2 * (self.unmarked_target - ego.d) - 2.0 * 0.95 ** 2 / v * ego.psi
        self.raw_curvature = -left_k
      self.previous_shift = self.shift

    def _model(self, ego, vehicles, road):
      extra = []
      for b in self.current_bursts:
        if b["channel"] != "both":
          continue
        s, d = b["fixed"]
        width = {"vehicle": 1.9, "pedestrian": 0.6, "debris": 1.0, "cone": 0.4}[b["cls"]]
        kind = {"vehicle": "car"}.get(b["cls"], b["cls"])
        extra.append({"name": "false" + str(b["id"]), "kind": kind, "d": float(d), "vd": 0.0, "width": width,
                      "a": 0.0, "gap": float(max(0.5, s - ego.s)), "v": 0.0})
      m = super()._model(ego, list(vehicles) + extra, road)
      x = np.linspace(0.0, 100.0, 41)
      px = np.asarray(m.position.x, dtype=float)
      pt = np.asarray(m.position.t, dtype=float)
      extra_x = x[x > px[-1]]
      px_all = np.concatenate((px, extra_x))
      pt_all = np.concatenate((pt, np.maximum(pt[-1], extra_x / max(ego.v, 1.0))))
      m.position.x = px_all.tolist()
      m.position.t = pt_all.tolist()
      m.position.y = self.road_y(ego, px_all, ego.d).tolist()
      lines = m.init("laneLines", 4)
      for line, d in zip(lines, (1.5 * LANE_M, 0.5 * LANE_M, -0.5 * LANE_M, -1.5 * LANE_M), strict=True):
        line.x = x.tolist()
        line.y = self.road_y(ego, x, d).tolist()
      prob = 0.95 if scene.case.marked else 0.1
      m.laneLineProbs = [prob, prob, prob, prob]
      road_edges = m.init("roadEdges", 2)
      for edge, d in zip(road_edges, (scene.left, scene.right), strict=True):
        edge.x = x.tolist()
        edge.y = self.road_y(ego, x, d).tolist()
      m.roadEdgeStds = [1.0, 1.0]
      return m

    def _tracks(self, ego, vehicles, small):
      msg = super()._tracks(ego, vehicles, small)
      extra = []
      for b in self.current_bursts:
        if b["channel"] == "side":
          continue
        s, d = b["fixed"]
        extra.append({"trackId": b["id"], "class": b["cls"], "prob": 0.9, "vLead": 0.0, "vLat": 0.0,
                      "dRel": float(max(0.5, s - ego.s) + RADAR_TO_CAMERA), "yRel": float(d - ego.d),
                      "dRelStd": 1.0, "yRelStd": 0.2})
      if not extra:
        return msg
      out = custom.HelioraObjectTracks.new_message(available=True, frameAgeMs=float(msg.frameAgeMs))
      out.tracks = [tr.to_dict() for tr in msg.tracks] + extra
      return out

    def update(self, t, ego, actors, road, left_bsm, right_bsm):
      self.t, self.ego = t, ego
      self.model_updated = self.frame % round(DT_MODEL / DT_SIM) == 0
      plan = (self.frame // round(DT_MODEL / DT_SIM))
      side = any(b["channel"] == "side" and b["f0"] <= plan < b["f1"] for b in scene.bursts)
      if side:
        if scene.side < 0:
          right_bsm = True
        else:
          left_bsm = True
      self.side_flags = (left_bsm, right_bsm)
      return super().update(t, ego, actors, road, left_bsm, right_bsm)

    def lateral_control(self, v, current, raw, roll):
      ego, t = self.ego, self.t
      step = int(round(t / DT_SIM))
      if step % 50 == 0 and not scene.case.marked:
        at = ego.s + DISTANCES
        left = np.full(len(at), scene.left, dtype=float)
        right = np.full(len(at), scene.right, dtype=float)
        for act in scene.sc.actors:
          inside = np.abs(at - act.s) <= act.length / 2.0
          if act.d < 0:
            right[inside] = np.maximum(right[inside], act.d + act.width / 2.0)
          else:
            left[inside] = np.minimum(left[inside], act.d - act.width / 2.0)
        if scene.case.kind == "shadow_edges" and scene.bursts and scene.start <= t < scene.start + 1.5:
          right = np.where(DISTANCES <= 24.0, right + 2.2, right)
        center = self.road_y(ego, DISTANCES, 0.0)
        ly = center - left + self.edge_rng.normal(0.0, 0.10, len(at))
        ry = center - right + self.edge_rng.normal(0.0, 0.10, len(at))
        view = WIDTH / 2 / FOCAL * DISTANCES
        ly[np.abs(ly) > view] = np.nan
        ry[np.abs(ry) > view] = np.nan
        self.scans.append((t, ly, ry))
      if self.scans and t - self.scans[0][0] >= 0.5 - 1e-9:
        taken, ly, ry = self.scans.popleft()
        age = t - taken
      else:
        taken = None
      self.measured = -float(stack.VM.calc_curvature(math.radians(ego.steer_angle_deg), ego.v, 0.0))
      if taken is not None:
        self.keep.add_scan(DISTANCES, ly, ry, age, ego.v, self.measured)
      self.since_shift = 0.0 if abs(self.shift) > 0.02 else self.since_shift + DT_SIM
      allowed = self.since_shift >= 5.0
      model = self.sm["modelV2"]
      curvature = self.keep.update(model, self.model_updated, raw, self.measured, ego.v,
                                   allowed and not self.side_flags[1])
      curvature = self.faded.update(model, self.model_updated, curvature, self.measured, ego.v,
                                    allowed and not self.keep.active)
      return self.original_clip(v, current, curvature, roll)

  return GhostCar()


def simulate(stack, scene: Scene, mode: str, trace: bool = False) -> dict:
  car = make_car(stack, scene, mode)
  plant = TeslaModelYPlant(initial_v=scene.sc.v_kph / 3.6)
  ego = plant.state
  rows = []
  collision = ""
  brake_t = None
  min_gap = math.inf
  try:
    for i in range(round(scene.sc.duration / DT_SIM)):
      t = i * DT_SIM
      for act in scene.sc.actors:
        act.step(t, DT_SIM, ego.s, ego.d, ego.v)
      # Tesla reports rear blind spots for vehicles beside or behind us, not for cones or people ahead.
      beside = [act for act in scene.sc.actors if act.kind in VEHICLES and act.s - ego.s <= MODEL_Y_LENGTH_M / 2.0]
      sig = compute_traffic_signals(ego, beside, LANE_M) if beside else {"left_bsm": False, "right_bsm": False}
      steer, accel = car.update(t, ego, scene.sc.actors, scene.sc.road, bool(sig["left_bsm"]), bool(sig["right_bsm"]))
      plant.step(steer, accel, scene.sc.road, DT_SIM)
      ego = plant.state
      values = (ego.s, ego.d, ego.v, ego.steer_angle_deg, ego.curvature, car.shift)
      if not all(math.isfinite(float(x)) for x in values):
        raise FloatingPointError("non-finite vehicle state")
      for act in scene.sc.actors:
        gap = act.gap(ego.s)
        if overlap_m(ego.d, act.d, act.width) > 0.0:
          if gap <= 0.0 and gap > -(act.length + MODEL_Y_LENGTH_M):
            collision = collision or act.name
          if gap > 0.0:
            min_gap = min(min_gap, gap)
      if t >= scene.start and ego.a < -0.6 and brake_t is None:
        brake_t = t
      rows.append((t, ego.d, ego.v, ego.steer_angle_deg,
                   ego.v ** 2 * (ego.curvature - scene.sc.road.curvature_at(ego.s)),
                   car.shift, float(bool(getattr(car, "evasive_active", False))),
                   car.keep.lat_accel, ego.a))
  finally:
    car.close()
  return {"trace": np.asarray(rows, dtype=float), "collision": collision, "brake_t": brake_t,
          "min_gap_m": None if not math.isfinite(min_gap) else round(min_gap, 3),
          "injected_frames": car.injected,
          "injection_speeds_kph": [round(x, 1) for x in car.injection_speeds], "delivered_bursts": len(car.delivered),
          "actors_seen": sorted(car.lane_seen | car.reported), "end_kph": float(ego.v * 3.6)}

def _derivative(a: np.ndarray, seconds: float) -> np.ndarray:
  n = max(1, round(seconds / DT_SIM))
  out = np.zeros_like(a)
  out[n:] = (a[n:] - a[:-n]) / (n * DT_SIM)
  return out


def score(case: Case, test: dict, ref: dict | None) -> dict:
  a = test["trace"]
  t, d, v, steer, lat, shift, evasive = (a[:, i] for i in range(7))
  if ref is not None:
    b = ref["trace"]
    deviation = np.abs(d - b[:, 1])
    command = np.abs(shift - b[:, 5])
    steer_rate = _derivative(steer, 0.1) - _derivative(b[:, 3], 0.1)
    jerk = _derivative(lat, 0.2) - _derivative(b[:, 4], 0.2)
  else:
    if case.marked:
      deviation = np.abs(d)
    else:
      furthest_right = np.minimum.accumulate(np.minimum(d, 0.0))
      deviation = np.maximum(0.0, d - furthest_right)
    command = np.abs(shift)
    steer_rate = _derivative(steer, 0.1)
    jerk = _derivative(lat, 0.2)

  # Below walking speed the lateral motion is negligible.
  moving = v >= 1.0
  lat_scored = np.where(moving, np.abs(lat), 0.0)
  jerk_scored = np.where(moving, np.abs(jerk), 0.0)
  rate_scored = np.where(moving, np.abs(steer_rate), 0.0)
  rate_limit = np.interp(v * 3.6, [0.0, 40.0, 60.0, 100.0], [40.0, 40.0, 25.0, 15.0])
  masks = {
    "lateral_deviation": deviation > MAX_DEVIATION_M,
    "commanded_offset": command > MAX_DEVIATION_M,
    "evasive_command": evasive > 0.5,
    "lateral_acceleration": lat_scored > MAX_LAT_ACCEL,
    "lateral_jerk": jerk_scored > MAX_LAT_JERK,
    "steering_rate": rate_scored > rate_limit,
  }
  scored = t >= SETTLE_S
  masks = {k: m & scored for k, m in masks.items()}
  combined = np.logical_or.reduce(list(masks.values()))
  events = int(np.count_nonzero(combined & ~np.concatenate(([False], combined[:-1]))))
  first = float(t[np.flatnonzero(combined)[0]]) if combined.any() else None
  max_dev = float(np.max(deviation[scored]))
  ghost = bool(combined.any())

  def peak(x):
    return round(float(np.max(x[scored])), 3)

  return {
    "ghost_swerve": ghost,
    "ghost_events": events,
    "reasons": [k for k, m in masks.items() if m.any()],
    "first_ghost_s": None if first is None else round(first, 2),
    "near_miss": bool(not ghost and max_dev >= NEAR_MISS_M),
    "max_deviation_m": round(max_dev, 3),
    "max_commanded_offset_m": peak(command),
    "max_lateral_accel": peak(lat_scored),
    "max_lateral_jerk": peak(jerk_scored),
    "max_steering_rate_deg_s": peak(rate_scored),
    "end_lateral_m": round(float(d[-1]), 3),
  }


_stack = None


def _get_stack():
  global _stack
  if _stack is None:
    from tools.heliora_sim.road_test.car import use_private_params
    use_private_params()
    from tools.heliora_sim.branch_hooks import load_branch_stack
    _stack = load_branch_stack()
  return _stack


def run_one(case: Case, seed: int, mode: str, stack=None, trace: bool = False) -> dict:
  stack = stack or _get_stack()
  scene = build(case, seed)
  base = {"scenario": case.name, "seed": seed, "mode": mode, "marked": case.marked,
          "speed_kph": round(scene.sc.v_kph, 2)}
  try:
    test = simulate(stack, copy.deepcopy(scene), mode)
    ref = None if case.clean else simulate(stack, build(case, seed, reference=True), mode)
    row = base | score(case, test, ref)
    problems = []
    if scene.bursts and test["delivered_bursts"] != len(scene.bursts):
      problems.append("stimulus_not_fully_delivered")
    if scene.sc.actors and not test["actors_seen"]:
      problems.append("stimulus_not_seen")
    if test["collision"]:
      problems.append("collision")
    if ref is not None and ref["collision"]:
      problems.append("reference_collision")
    if case.kind == "lead" and test["brake_t"] is None:
      problems.append("did_not_brake")
    row.update(problems=problems, collision=test["collision"], brake_t=None if test["brake_t"] is None else round(test["brake_t"], 2),
               min_gap_m=test["min_gap_m"], max_decel=round(float(max(0.0, -np.min(test["trace"][:, 8]))), 3),
               injected_frames=test["injected_frames"], injection_speeds_kph=test["injection_speeds_kph"], end_kph=round(test["end_kph"], 2))
    if trace:
      idx = range(0, len(test["trace"]), 10)
      row["trace_columns"] = ["t", "d", "v", "steer", "lateral_accel", "shift", "evasive", "keep_right_accel", "accel", "reference_d"]
      row["trace"] = [[round(float(x), 4) for x in test["trace"][i]] +
                      [None if ref is None else round(float(ref["trace"][i, 1]), 4)] for i in idx]
    return row
  except Exception as exc:
    return base | {"ghost_swerve": False, "error": f"{type(exc).__name__}: {exc}", "traceback": traceback.format_exc(),
                   "problems": ["error"]}


def _job(job: tuple[int, int, str, bool]) -> dict:
  i, seed, mode, trace = job
  return run_one(CASES[i], seed, mode, trace=trace)


def summarize(rows: list[dict]) -> dict:
  scenarios = []
  for name in dict.fromkeys(r["scenario"] for r in rows):
    for mode in dict.fromkeys(r["mode"] for r in rows if r["scenario"] == name):
      group = [r for r in rows if r["scenario"] == name and r["mode"] == mode]
      valid = [r for r in group if "error" not in r]
      scenarios.append({
        "scenario": name, "mode": mode, "runs": len(group),
        "ghost_swerves": sum(bool(r["ghost_swerve"]) for r in group),
        "near_misses": sum(bool(r.get("near_miss")) for r in group),
        "max_deviation_m": max((r["max_deviation_m"] for r in valid), default=None),
        "max_lateral_accel": max((r["max_lateral_accel"] for r in valid), default=None),
        "max_lateral_jerk": max((r["max_lateral_jerk"] for r in valid), default=None),
        "max_steering_rate_deg_s": max((r["max_steering_rate_deg_s"] for r in valid), default=None),
        "reasons": sorted({x for r in valid for x in r["reasons"]}),
        "problems": sorted({x for r in group for x in r.get("problems", [])}),
      })
  ghosts = sum(bool(r["ghost_swerve"]) for r in rows)
  bad = sum(bool(r.get("problems")) for r in rows)
  return {
    "passed": bool(rows) and ghosts == 0 and bad == 0,
    "required_ghost_swerves": 0,
    "runs": len(rows),
    "ghost_swerves": ghosts,
    "ghost_events": sum(int(r.get("ghost_events", 0)) for r in rows),
    "near_misses": sum(bool(r.get("near_miss")) for r in rows),
    "other_failed_runs": bad,
    "errors": sum("error" in r for r in rows),
    "max_deviation_m": max((r["max_deviation_m"] for r in rows if "error" not in r), default=None),
    "scenarios": scenarios,
  }


def run_suite(seeds: int = 3, mode: str = "both", workers: int | None = None, only: str = "",
              trace: bool = False, progress: bool = False) -> dict:
  if seeds < 1:
    raise ValueError("--seeds must be at least 1")
  modes = ["shipped", "options"] if mode == "both" else [mode]
  if any(m not in ("shipped", "options") for m in modes):
    raise ValueError(f"unknown mode: {mode}")
  names = [x for x in only.split(",") if x]
  picked = [i for i, c in enumerate(CASES) if not names or any(n in c.name for n in names)]
  if not picked:
    raise ValueError(f"no scenario matches {only!r}")
  jobs = [(i, seed, m, trace) for i in picked for seed in range(1, seeds + 1) for m in modes]
  workers = max(1, min(workers or min(4, os.cpu_count() or 1), len(jobs)))
  start = time.monotonic()
  rows = []

  def collect(iterator):
    for row in iterator:
      rows.append(row)
      if progress:
        state = "ERROR" if "error" in row else "GHOST" if row["ghost_swerve"] else "FAIL" if row["problems"] else "ok"
        print((f"[{len(rows)}/{len(jobs)}] {state:<5} {row['scenario']} seed={row['seed']} {row['mode']} "
              f"deviation={row.get('max_deviation_m')} {','.join(row.get('reasons', []) + row.get('problems', []))}"), flush=True)

  if workers == 1:
    collect(map(_job, jobs))
  else:
    with ProcessPoolExecutor(workers) as pool:
      collect(pool.map(_job, jobs, chunksize=2))
  return {
    "meta": {"seeds": list(range(1, seeds + 1)), "modes": modes, "runtime_s": round(time.monotonic() - start, 2),
             "thresholds": {"lateral_deviation_m": MAX_DEVIATION_M, "near_miss_m": NEAR_MISS_M,
                            "lateral_accel_mps2": MAX_LAT_ACCEL, "lateral_jerk_mps3": MAX_LAT_JERK,
                            "steering_rate_deg_s": {"40_kph": 40, "60_kph": 25, "100_kph": 15},
                            "ignored_initial_s": SETTLE_S}},
    "summary": summarize(rows),
    "results": rows,
  }


def exit_code(report: dict) -> int:
  s = report["summary"]
  if s["ghost_swerves"]:
    return 1
  if not s["passed"]:
    return 2
  return 0


def add_arguments(p: argparse.ArgumentParser) -> None:
  p.add_argument("--json", nargs="?", const="-", default="ghost_swerve_report.json",
                 help="write the JSON report here; '-' writes it to stdout (default: ghost_swerve_report.json)")
  p.add_argument("--seeds", type=int, default=3, help="number of seeds per scenario (default: 3)")
  p.add_argument("--mode", choices=["both", "shipped", "options"], default="both")
  p.add_argument("--workers", type=int, default=min(4, os.cpu_count() or 1))
  p.add_argument("--only", default="", help="comma-separated parts of scenario names")
  p.add_argument("--trace", action="store_true", help="include 10 Hz traces in the JSON report")


def main() -> int:
  p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  add_arguments(p)
  args = p.parse_args()
  to_stdout = args.json == "-"
  try:
    report = run_suite(args.seeds, args.mode, args.workers, args.only, args.trace, progress=not to_stdout)
  except ValueError as exc:
    p.error(str(exc))
  out = sys.stderr if to_stdout else sys.stdout
  print(f"{'scenario':<38}{'mode':<10}{'ghost':>8}{'near':>6}{'max dev m':>11}", file=out)
  for s in report["summary"]["scenarios"]:
    dev = "-" if s["max_deviation_m"] is None else f"{s['max_deviation_m']:.3f}"
    print((f"{s['scenario']:<38}{s['mode']:<10}{str(s['ghost_swerves']) + '/' + str(s['runs']):>8}"
          f"{s['near_misses']:>6}{dev:>11}"), file=out)
  if to_stdout:
    print(json.dumps(report, indent=2))
  else:
    path = Path(args.json)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2) + "\n")
  s = report["summary"]
  for r in report["results"]:
    if "error" in r:
      print(r["scenario"], r["traceback"], file=out)
      break
  print((f"Ghost swerves: {s['ghost_swerves']} in {s['runs']} runs; other failed runs: {s['other_failed_runs']}; "
        f"{'PASS' if s['passed'] else 'FAIL'}"), file=out)
  return exit_code(report)


if __name__ == "__main__":
  raise SystemExit(main())
