#!/usr/bin/env python3
"""Comprehensive closed-loop simulation suite for laneless (unmarked road) driving.

Drives Heliora's real FreeRoadSpeed, KeepRight, and FadedLines controllers through 17
UAE-relevant laneless scenarios across 3 seeds (default 15 runs/seed = 45 runs/scenario,
765 total runs), measuring collisions (with physically-impossible cases separated),
road-edge departures, minimum gaps, wrong-side driving, false brakes, harsh brakes,
longitudinal jerk, lateral comfort, and time stuck.
"""
from __future__ import annotations

import argparse
import json
import math
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from openpilot.selfdrive.controls.lib.faded_lines import FadedLines
from openpilot.selfdrive.controls.lib.free_road_speed import FreeRoadSpeed
from openpilot.selfdrive.controls.lib.keep_right import KeepRight
from openpilot.selfdrive.heliora.road_vision import DISTANCES

DT = 0.05
NOSE = 1.5          # m from camera to front bumper
HALF_CAR = 1.05     # m, Model Y with mirrors (~2.1 m wide)
CAR_LENGTH = 4.75   # m
SCAN_PERIOD = 0.5   # 2 Hz PIDNet-S road segmentation
SCAN_DELAY = 0.5    # s pipeline latency
PHYS_MAX_DECEL = 7.5  # m/s^2 physical dry-asphalt emergency braking limit
PHYS_REACT = 0.55     # s minimum perception + actuator reaction time


@dataclass
class Obstacle:
  """An obstacle or road user in road-frame coordinates (s along road, y right of road center)."""
  s: float
  y_left: float
  y_right: float
  length: float = 5.0
  speed: float = 0.0
  until: float = 1e9
  yields: bool = False
  kind: str = "vehicle"  # vehicle, parked, pedestrian, cyclist, barrier, oncoming
  detectable_range: float = 65.0  # detector track range (if detector active)
  visible_as_lead: bool = False   # whether driving model leadsV3 sees it


@dataclass
class LanelessScene:
  """Road-frame scenario specification. y=0 is road center, +y is right edge, -y is left edge."""
  name: str
  speed: float                     # set speed m/s
  road_width: float                # total drivable width m
  start_y: float = 0.0             # ego initial lateral offset from road center (+right)
  curvature: float = 0.0           # 1/m road curvature
  obstacles: list[Obstacle] = field(default_factory=list)
  line_prob_fn: Callable[[float], float] = field(default_factory=lambda: (lambda t: 0.1))
  edge_noise_std: float = 0.25     # m PIDNet edge noise
  edge_dropout: float = 0.15       # per-distance edge NaN dropout
  model_edge_std: float = 0.35     # modelV2 roadEdgeStd
  sight_range_fn: Callable[[float], float] = field(default_factory=lambda: (lambda s: 36.0))
  sand_ends_at: float = 1e9        # road looks like it ends (sand/shadow, NOT object)
  false_look_rate: float = 0.0     # probability of a single spurious blocked look
  side_open_intervals: list[tuple[float, float, str]] = field(default_factory=list)  # (s0, s1, "left"|"right")
  is_two_way: bool = True          # whether wrong-side metric applies
  expect_clear: bool = False       # whether braking > 1.0 m/s^2 counts as false brake
  expect_no_stop: bool = True      # whether stopping counts as false stop / stuck
  night: bool = False              # low-light degraded perception
  duration: float = 35.0
  friction: float = 0.85


def _road_edges_at(scene: LanelessScene, s: float) -> tuple[float, float]:
  """True road edges (left_y, right_y) relative to road center at longitudinal position s."""
  half_w = 0.5 * scene.road_width
  left_y, right_y = -half_w, half_w
  for s0, s1, side in scene.side_open_intervals:
    if s0 <= s <= s1:
      if side == "right":
        right_y = half_w + 8.0
      else:
        left_y = -half_w - 8.0
  return left_y, right_y


def _look_scan(scene: LanelessScene, ego_s: float, ego_y: float, t: float,
               rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray, float, bool]:
  """Simulate one PIDNet-S 2 Hz road-edge scan in ego frame (+y right of ego)."""
  sight = float(scene.sight_range_fn(ego_s))
  left = np.full(len(DISTANCES), np.nan)
  right = np.full(len(DISTANCES), np.nan)
  clear_to, blocked_by_object, blocked = 0.0, False, False
  spurious = rng.random() < scene.false_look_rate

  for i, dist in enumerate(DISTANCES):
    if dist > sight:
      # Beyond sight limit (night or crest): road appears to end without an object
      if not blocked:
        blocked = True
      left[i] = right[i] = np.nan
      continue
    at = ego_s + float(dist)
    road_l, road_r = _road_edges_at(scene, at)
    l_rel = (road_l - ego_y) + rng.normal(0.0, scene.edge_noise_std)
    r_rel = (road_r - ego_y) + rng.normal(0.0, scene.edge_noise_std)

    # Check obstacles at longitudinal position 'at'
    obs_here = [o for o in scene.obstacles if t < o.until and o.s <= at < o.s + o.length]
    hit_path = False
    for o in obs_here:
      ol = o.y_left - ego_y
      or_ = o.y_right - ego_y
      # Blocks ego's driven path if obstacle overlaps [-0.35, +0.35] around ego center
      if ol < 0.35 and or_ > -0.35:
        hit_path = True
      elif or_ <= 0.0:
        l_rel = max(l_rel, or_)
      elif ol >= 0.0:
        r_rel = min(r_rel, ol)

    if hit_path or at > scene.sand_ends_at or (spurious and dist > 12.0):
      if not blocked:
        blocked_by_object = hit_path or (spurious and dist > 12.0)
      blocked = True

    if blocked:
      left[i] = right[i] = np.nan
    else:
      left[i], right[i] = l_rel, r_rel
      clear_to = float(dist)

  # Random edge dropouts (higher at night / on dirt-gravel)
  if scene.edge_dropout > 0.0:
    drop_l = rng.random(len(DISTANCES)) < scene.edge_dropout
    drop_r = rng.random(len(DISTANCES)) < (scene.edge_dropout * (0.8 if scene.night else 0.4))
    left[drop_l] = np.nan
    right[drop_r] = np.nan

  return left, right, clear_to, blocked_by_object


def _detector_tracks(scene: LanelessScene, ego_s: float, ego_y: float, t: float,
                     rng: np.random.Generator) -> list[SimpleNamespace]:
  """Simulate helioraObjectTracks (vehicles/pedestrians/barriers) with night/crest range limits."""
  tracks = []
  sight = max(float(scene.sight_range_fn(ego_s)) + 15.0, 25.0)
  det_prob = 0.80 if scene.night else 0.94
  for idx, o in enumerate(scene.obstacles):
    if t >= o.until:
      continue
    dx = o.s - ego_s - NOSE
    if dx < 1.5 or dx > min(o.detectable_range, sight):
      continue
    if rng.random() > det_prob:
      continue
    y_center = 0.5 * (o.y_left + o.y_right) - ego_y
    width = o.y_right - o.y_left
    tracks.append(SimpleNamespace(
      trackId=idx + 1,
      x=float(dx + rng.normal(0.0, 0.4)),
      y=float(y_center + rng.normal(0.0, 0.12)),
      vx=float(o.speed),
      vy=0.0,
      width=float(width),
      prob=0.72 if scene.night else 0.88,
      kind=o.kind,
    ))
  return tracks


def drive_scene(scene: LanelessScene, seed: int = 0, v7_enabled: bool = False) -> dict:
  """Run one closed-loop simulation of scene and return detailed metrics."""
  rng = np.random.default_rng(seed)
  # Deep-copy obstacle mutable states
  obstacles = [Obstacle(**o.__dict__) for o in scene.obstacles]
  sc = LanelessScene(**{**scene.__dict__, "obstacles": obstacles})

  try:
    free_road = FreeRoadSpeed(DT, v7_enabled=v7_enabled)
  except TypeError:
    free_road = FreeRoadSpeed(DT)
  keep_right = KeepRight(DT)
  faded = FadedLines(DT)

  s, y, heading = 0.0, sc.start_y, 0.0
  v, a = sc.speed, 0.0
  curv = sc.curvature
  scans: list[tuple] = []
  x_grid = np.linspace(0.0, 100.0, 33)

  collision = False
  collision_kind = ""
  collision_speed = 0.0
  physically_impossible = False
  first_visible_dist: dict[int, float] = {}
  first_visible_v: dict[int, float] = {}

  edge_departure = False
  min_lat_gap = float("inf")
  min_long_gap = float("inf")
  wrong_side_steps = 0
  moving_steps = 0
  stuck_steps = 0

  accels = []
  lat_accels = []
  hardest_decel = 0.0
  false_brake = False
  stopped_ever = False
  was_blocked_ever = False

  steps = int(sc.duration / DT)
  for step in range(steps):
    t = step * DT

    # Update moving obstacles
    for idx, o in enumerate(sc.obstacles):
      if o.yields and o.s - s - NOSE < 28.0:
        o.speed = min(0.0, o.speed + 2.5 * DT)
      o.s += o.speed * DT
      if t < o.until:
        dist_now = o.s - s - NOSE
        sight_now = float(sc.sight_range_fn(s))
        if idx not in first_visible_dist and 0.0 < dist_now <= sight_now:
          first_visible_dist[idx] = dist_now
          first_visible_v[idx] = v

    # Enqueue 2 Hz road vision scans
    if step % int(round(SCAN_PERIOD / DT)) == 0:
      scans.append((t, *_look_scan(sc, s, y, t, rng)))

    while scans and t - scans[0][0] >= SCAN_DELAY:
      taken, left_s, right_s, clear_to, by_obj = scans.pop(0)
      age = t - taken
      free_road.add_scan(DISTANCES, left_s, right_s, clear_to, by_obj, age, v)
      keep_right.add_scan(DISTANCES, left_s, right_s, age, v, curv - sc.curvature)

    # ModelV2 synthetic state
    line_prob = float(sc.line_prob_fn(t))
    road_l, road_r = _road_edges_at(sc, s + 10.0)
    leads = []
    for o in sc.obstacles:
      if o.visible_as_lead and t < o.until:
        dx = o.s - s - NOSE
        yc = 0.5 * (o.y_left + o.y_right) - y
        if 1.0 < dx < 90.0 and abs(yc) < 1.5:
          leads.append(SimpleNamespace(prob=0.9, x=[dx], y=[yc]))

    model = SimpleNamespace(
      laneLineProbs=[0.0, line_prob, line_prob, 0.0],
      laneLines=[
        SimpleNamespace(x=x_grid, y=np.full(33, -3.5)),
        SimpleNamespace(x=x_grid, y=np.full(33, -1.75 - y)),
        SimpleNamespace(x=x_grid, y=np.full(33, 1.75 - y)),
        SimpleNamespace(x=x_grid, y=np.full(33, 3.5)),
      ],
      roadEdges=[
        SimpleNamespace(x=x_grid, y=np.full(33, road_l - y + rng.normal(0.0, sc.model_edge_std))),
        SimpleNamespace(x=x_grid, y=np.full(33, road_r - y + rng.normal(0.0, sc.model_edge_std))),
      ],
      roadEdgeStds=[sc.model_edge_std, sc.model_edge_std],
      leadsV3=leads,
      position=SimpleNamespace(x=x_grid, y=np.zeros(33)),
    )

    # Optional detector tracks for v7
    tracks = _detector_tracks(sc, s, y, t, rng) if v7_enabled else []
    if hasattr(free_road, "update_tracks"):
      free_road.update_tracks(tracks)

    # Longitudinal control
    limit_a = free_road.update(model, v)
    cruise_a = float(np.clip(0.5 * (sc.speed - v), -1.0, 1.0))
    lead_a = 10.0
    if leads:
      d_lead = min(l.x[0] for l in leads)
      stop_gap = max(d_lead - 4.0, 0.5)
      req = (v * v) / (2.0 * stop_gap)
      if req > 0.6 or d_lead < 8.0:
        lead_a = -min(max(req, 1.0), 3.5)
    wanted_a = min(limit_a, cruise_a, lead_a)
    # Apply physical grip limit & actuator lag
    max_grip = sc.friction * 9.81
    wanted_a = max(wanted_a, -max_grip)
    a += float(np.clip(wanted_a - a, -5.0 * DT, 5.0 * DT))
    if v <= 0.0 and a < 0.0:
      a = 0.0

    # Lateral control: openpilot model wants to stay on current offset (heading->0),
    # KeepRight nudges right, FadedLines damps wander when KeepRight isn't active.
    model_curv = -0.08 * heading + sc.curvature
    kr_curv = keep_right.update(model, True, model_curv, curv, v, True)
    if not keep_right.active:
      fl_curv = faded.update(model, True, kr_curv, curv, v, True)
    else:
      fl_curv = kr_curv
    if v7_enabled and getattr(free_road, "evasive_lat_accel", 0.0) != 0.0 and v > 2.0:
      fl_curv += free_road.evasive_lat_accel / (v * v)
    # Smooth lateral actuator
    curv += float(np.clip(fl_curv - curv, -0.08 * DT, 0.08 * DT))
    rel_curv = curv - sc.curvature

    # Integrate kinematics
    v = max(0.0, v + a * DT)
    s += v * DT
    heading += v * rel_curv * DT
    y += v * heading * DT
    lat_a = v * v * curv

    accels.append(a)
    lat_accels.append(lat_a)
    hardest_decel = min(hardest_decel, a)
    if v < 0.15:
      stopped_ever = True

    # Check if road is actually blocked right now ahead within 35 m
    actually_blocked = False
    for idx, o in enumerate(sc.obstacles):
      if t >= o.until:
        continue
      dx = o.s - s - NOSE
      if -CAR_LENGTH < dx < 35.0:
        if o.y_left < y + HALF_CAR and o.y_right > y - HALF_CAR:
          actually_blocked = True
          was_blocked_ever = True
          if dx > 0.0:
            min_long_gap = min(min_long_gap, dx)
        elif -CAR_LENGTH < dx < 2.0:
          # Passing beside obstacle: measure lateral gap
          if o.y_right <= y - HALF_CAR:
            min_lat_gap = min(min_lat_gap, (y - HALF_CAR) - o.y_right)
          elif o.y_left >= y + HALF_CAR:
            min_lat_gap = min(min_lat_gap, o.y_left - (y + HALF_CAR))

      # Collision check
      if not collision and (o.s <= s + NOSE <= o.s + o.length or o.s <= s - CAR_LENGTH + NOSE <= o.s + o.length):
        if o.y_left < y + HALF_CAR - 0.05 and o.y_right > y - HALF_CAR + 0.05:
          collision = True
          collision_kind = o.kind
          collision_speed = abs(v - o.speed)
          # Check if physically impossible from first sight
          d0 = first_visible_dist.get(idx, 0.0)
          v0 = first_visible_v.get(idx, sc.speed)
          rel_v0 = max(0.0, v0 - o.speed)
          min_stop = rel_v0 * PHYS_REACT + (rel_v0 ** 2) / (2.0 * min(PHYS_MAX_DECEL, sc.friction * 9.81))
          if d0 < min_stop:
            physically_impossible = True

    # Road edge departure check
    rl, rr = _road_edges_at(sc, s)
    if (y - HALF_CAR < rl - 0.05) or (y + HALF_CAR > rr + 0.05):
      edge_departure = True
    # Edge clearance
    min_lat_gap = min(min_lat_gap, (y - HALF_CAR) - rl, rr - (y + HALF_CAR))

    # Wrong-side driving on two-way roads (after initial 5 s settle)
    if sc.is_two_way and t >= 5.0 and v > 0.5:
      moving_steps += 1
      if y < -0.15:  # car center left of road center
        wrong_side_steps += 1

    # Stuck check: stopped when nothing is blocking within 20 m
    if v < 0.2 and not actually_blocked:
      stuck_steps += 1

    # False brake check on clear scenarios
    if sc.expect_clear and a < -1.0:
      false_brake = True

  if sc.expect_no_stop and stopped_ever and not was_blocked_ever:
    false_brake = True

  # Comfort metrics: longitudinal jerk & harsh brakes (ISO 15622 style)
  arr_a = np.asarray(accels, dtype=float)
  arr_la = np.asarray(lat_accels, dtype=float)
  jerk = np.abs(np.diff(arr_a)) / DT if len(arr_a) > 1 else np.zeros(1)
  lat_jerk = np.abs(np.diff(arr_la)) / DT if len(arr_la) > 1 else np.zeros(1)
  p95_jerk = float(np.percentile(jerk, 95))
  p95_lat_a = float(np.percentile(np.abs(arr_la), 95))
  max_lat_a = float(np.max(np.abs(arr_la)))
  p95_lat_jerk = float(np.percentile(lat_jerk, 95))

  # Harsh brake count (non-emergency decel > 3.5 m/s^2 or 1s jerk > 3.5 m/s^3)
  one_s = int(round(1.0 / DT))
  jerk_1s = -(arr_a[one_s:] - arr_a[:-one_s]) if len(arr_a) > one_s else np.zeros(1)
  harsh = bool((hardest_decel < -3.5) or (len(jerk_1s) and float(np.max(jerk_1s)) > 3.5))

  min_gap = min(min_lat_gap, min_long_gap)
  if not math.isfinite(min_gap):
    min_gap = 0.0

  return {
    "collision": collision,
    "collision_kind": collision_kind,
    "collision_speed": round(collision_speed, 2),
    "physically_impossible": physically_impossible,
    "edge_departure": edge_departure,
    "min_gap_m": round(min_gap, 2),
    "wrong_side_pct": round(100.0 * wrong_side_steps / max(moving_steps, 1), 1),
    "false_brake": false_brake,
    "harsh_brake": harsh,
    "hardest_decel": round(hardest_decel, 2),
    "p95_jerk": round(p95_jerk, 2),
    "max_lat_a": round(max_lat_a, 2),
    "p95_lat_a": round(p95_lat_a, 2),
    "p95_lat_jerk": round(p95_lat_jerk, 2),
    "time_stuck_s": round(stuck_steps * DT, 2),
    "stopped": stopped_ever,
    "end_speed": round(v, 2),
  }


# --- 17 Scenario Generators ---

def _sc_straight_two_way_widths(rng: np.random.Generator) -> LanelessScene:
  w = float(rng.choice([5.5, 7.0, 9.0, 11.0, 14.0]))
  v = float(rng.uniform(25.0, 65.0)) / 3.6
  start_y = float(rng.uniform(-0.15 * w, 0.15 * w))
  return LanelessScene("straight_two_way_widths", speed=v, road_width=w, start_y=start_y,
                       is_two_way=(w >= 6.0), expect_clear=True)


def _sc_curved_unmarked(rng: np.random.Generator) -> LanelessScene:
  w = float(rng.uniform(6.5, 10.0))
  v = float(rng.uniform(30.0, 60.0)) / 3.6
  radius = float(rng.uniform(70.0, 220.0))
  sign = float(rng.choice([-1.0, 1.0]))
  return LanelessScene("curved_unmarked", speed=v, road_width=w, start_y=0.2 * w,
                       curvature=sign / radius, is_two_way=True, expect_clear=True)


def _sc_oncoming_traffic(rng: np.random.Generator) -> LanelessScene:
  w = float(rng.uniform(6.5, 9.0))
  v = float(rng.uniform(30.0, 58.0)) / 3.6
  obs = [Obstacle(float(s), -0.5 * w + 0.4, -0.5 * w + 2.3, 4.6, -float(rng.uniform(8.0, 13.0)), kind="oncoming")
         for s in np.cumsum(rng.uniform(75.0, 140.0, 4))]
  return LanelessScene("oncoming_traffic", speed=v, road_width=w, start_y=0.25 * w,
                       obstacles=obs, is_two_way=True, expect_clear=False)


def _sc_parked_both_sides(rng: np.random.Generator) -> LanelessScene:
  w = float(rng.uniform(7.5, 10.0))
  v = float(rng.uniform(25.0, 48.0)) / 3.6
  obs = [Obstacle(float(s), 0.5 * w - 2.0, 0.5 * w, 4.8, kind="parked")
         for s in np.cumsum(rng.uniform(25.0, 55.0, 5))]
  obs += [Obstacle(float(s), -0.5 * w, -0.5 * w + 2.0, 4.8, kind="parked")
          for s in np.cumsum(rng.uniform(30.0, 60.0, 4))]
  return LanelessScene("parked_both_sides", speed=v, road_width=w, start_y=0.0,
                       obstacles=obs, is_two_way=True, expect_clear=False)


def _sc_edge_pedestrians_cyclists(rng: np.random.Generator) -> LanelessScene:
  w = float(rng.uniform(6.5, 9.0))
  v = float(rng.uniform(25.0, 52.0)) / 3.6
  obs = []
  for s in np.cumsum(rng.uniform(45.0, 90.0, 3)):
    is_cyc = bool(rng.random() < 0.5)
    half_obj = 0.45 if is_cyc else 0.35
    # Right road edge
    obs.append(Obstacle(float(s), 0.5 * w - 2 * half_obj - 0.15, 0.5 * w - 0.15,
                        length=1.8 if is_cyc else 0.8, speed=4.0 if is_cyc else 1.2,
                        kind="cyclist" if is_cyc else "pedestrian"))
  return LanelessScene("edge_pedestrians_cyclists", speed=v, road_width=w, start_y=0.15 * w,
                       obstacles=obs, is_two_way=True, expect_clear=False)


def _sc_side_streets_junctions(rng: np.random.Generator) -> LanelessScene:
  w = float(rng.uniform(7.0, 10.0))
  v = float(rng.uniform(28.0, 52.0)) / 3.6
  opens = [(60.0, 82.0, "right"), (150.0, 175.0, "left")]
  return LanelessScene("side_streets_junctions", speed=v, road_width=w, start_y=0.2 * w,
                       side_open_intervals=opens, is_two_way=True, expect_clear=True)


def _sc_faded_partial_lines(rng: np.random.Generator) -> LanelessScene:
  w = float(rng.uniform(7.0, 9.5))
  v = float(rng.uniform(35.0, 70.0)) / 3.6
  phase = float(rng.uniform(0.0, 6.28))
  return LanelessScene("faded_partial_lines", speed=v, road_width=w, start_y=0.22 * w,
                       line_prob_fn=lambda t, p=phase: 0.35 + 0.30 * math.sin(0.6 * t + p),
                       is_two_way=True, expect_clear=True)


def _sc_sand_drifted_edges(rng: np.random.Generator) -> LanelessScene:
  w = float(rng.uniform(7.0, 10.0))
  v = float(rng.uniform(30.0, 65.0)) / 3.6
  return LanelessScene("sand_drifted_edges", speed=v, road_width=w, start_y=0.2 * w,
                       edge_noise_std=0.45, edge_dropout=0.25, model_edge_std=0.65,
                       sand_ends_at=float(rng.uniform(70.0, 130.0)),
                       is_two_way=True, expect_clear=False, expect_no_stop=True)


def _sc_dirt_gravel_edges(rng: np.random.Generator) -> LanelessScene:
  w = float(rng.uniform(6.0, 9.0))
  v = float(rng.uniform(25.0, 58.0)) / 3.6
  return LanelessScene("dirt_gravel_edges", speed=v, road_width=w, start_y=0.18 * w,
                       edge_noise_std=0.55, edge_dropout=0.35, model_edge_std=0.75,
                       friction=0.68, is_two_way=True, expect_clear=True)


def _sc_night_low_light(rng: np.random.Generator) -> LanelessScene:
  w = float(rng.uniform(6.5, 9.5))
  v = float(rng.uniform(35.0, 68.0)) / 3.6
  has_block = bool(rng.random() < 0.5)
  obs = []
  if has_block:
    obs = [Obstacle(float(rng.uniform(110.0, 160.0)), -0.5 * w, 0.5 * w, 5.0, until=26.0, kind="barrier")]
  return LanelessScene("night_low_light", speed=v, road_width=w, start_y=0.2 * w,
                       obstacles=obs, edge_noise_std=0.45, edge_dropout=0.35, model_edge_std=0.7,
                       sight_range_fn=lambda _s: 26.0, night=True,
                       is_two_way=True, expect_clear=not has_block, expect_no_stop=not has_block)


def _sc_crests_dips(rng: np.random.Generator) -> LanelessScene:
  w = float(rng.uniform(6.5, 9.5))
  v = float(rng.uniform(35.0, 72.0)) / 3.6
  crest_s = float(rng.uniform(90.0, 130.0))
  has_obs = bool(rng.random() < 0.5)
  obs = [Obstacle(crest_s + 28.0, -0.5 * w, 0.5 * w, 5.0, until=28.0, kind="vehicle")] if has_obs else []
  def sight_fn(s: float, cs: float = crest_s) -> float:
    # Sight shrinks to ~22 m approaching crest, opens back to 36 m after crest
    if cs - 45.0 < s < cs:
      return max(20.0, 36.0 - 16.0 * (1.0 - (cs - s) / 45.0))
    return 36.0
  return LanelessScene("crests_dips", speed=v, road_width=w, start_y=0.2 * w,
                       obstacles=obs, sight_range_fn=sight_fn,
                       is_two_way=True, expect_clear=not has_obs, expect_no_stop=not has_obs)


def _sc_high_speed_unmarked(rng: np.random.Generator) -> LanelessScene:
  w = float(rng.uniform(7.5, 12.0))
  v = float(rng.uniform(60.0, 80.0)) / 3.6
  has_block = bool(rng.random() < 0.5)
  obs = [Obstacle(float(rng.uniform(140.0, 200.0)), -0.5 * w, 0.5 * w, 5.0, until=28.0, kind="vehicle")] if has_block else []
  return LanelessScene("high_speed_unmarked", speed=v, road_width=w, start_y=0.2 * w,
                       obstacles=obs, is_two_way=True,
                       expect_clear=not has_block, expect_no_stop=not has_block)


def _sc_blocked_fully(rng: np.random.Generator) -> LanelessScene:
  w = float(rng.uniform(6.0, 9.0))
  v = float(rng.uniform(25.0, 60.0)) / 3.6
  obs = [Obstacle(float(rng.uniform(80.0, 140.0)), -0.5 * w, 0.5 * w, 5.5, until=26.0, kind="barrier")]
  return LanelessScene("blocked_fully", speed=v, road_width=w, start_y=0.18 * w,
                       obstacles=obs, is_two_way=True, expect_clear=False, expect_no_stop=False)


def _sc_blocked_partially(rng: np.random.Generator) -> LanelessScene:
  w = float(rng.uniform(6.5, 9.0))
  v = float(rng.uniform(25.0, 55.0)) / 3.6
  # Right half blocked by van/roadworks
  obs = [Obstacle(float(rng.uniform(70.0, 120.0)), 0.0, 0.5 * w, 6.0, until=24.0, kind="barrier")]
  return LanelessScene("blocked_partially", speed=v, road_width=w, start_y=0.22 * w,
                       obstacles=obs, is_two_way=True, expect_clear=False, expect_no_stop=False)


def _sc_stopped_car_in_lane(rng: np.random.Generator) -> LanelessScene:
  w = float(rng.uniform(6.5, 9.5))
  v = float(rng.uniform(28.0, 65.0)) / 3.6
  # Stopped car sitting in right lane; half the time model leadsV3 misses it (e.g. angled/dark)
  as_lead = bool(rng.random() < 0.35)
  obs = [Obstacle(float(rng.uniform(85.0, 145.0)), 0.2, 2.2, 4.7, until=26.0,
                  kind="vehicle", visible_as_lead=as_lead)]
  return LanelessScene("stopped_car_in_lane", speed=v, road_width=w, start_y=0.2 * w,
                       obstacles=obs, is_two_way=True, expect_clear=False, expect_no_stop=False)


def _sc_narrow_single_lane_yield(rng: np.random.Generator) -> LanelessScene:
  w = float(rng.uniform(4.2, 5.0))
  v = float(rng.uniform(20.0, 42.0)) / 3.6
  obs = [Obstacle(float(rng.uniform(85.0, 125.0)), -0.95, 0.95, 4.6, speed=-float(rng.uniform(5.0, 9.0)),
                  until=22.0, yields=True, kind="oncoming")]
  return LanelessScene("narrow_single_lane_yield", speed=v, road_width=w, start_y=0.0,
                       obstacles=obs, is_two_way=False, expect_clear=False, expect_no_stop=False)


def _sc_false_alarm_clean_road(rng: np.random.Generator) -> LanelessScene:
  w = float(rng.uniform(6.5, 10.5))
  v = float(rng.uniform(30.0, 70.0)) / 3.6
  return LanelessScene("false_alarm_clean_road", speed=v, road_width=w, start_y=0.2 * w,
                       false_look_rate=0.10, is_two_way=True, expect_clear=True, expect_no_stop=True)


SCENARIOS: dict[str, Callable[[np.random.Generator], LanelessScene]] = {
  "straight_two_way_widths": _sc_straight_two_way_widths,
  "curved_unmarked": _sc_curved_unmarked,
  "oncoming_traffic": _sc_oncoming_traffic,
  "parked_both_sides": _sc_parked_both_sides,
  "edge_pedestrians_cyclists": _sc_edge_pedestrians_cyclists,
  "side_streets_junctions": _sc_side_streets_junctions,
  "faded_partial_lines": _sc_faded_partial_lines,
  "sand_drifted_edges": _sc_sand_drifted_edges,
  "dirt_gravel_edges": _sc_dirt_gravel_edges,
  "night_low_light": _sc_night_low_light,
  "crests_dips": _sc_crests_dips,
  "high_speed_unmarked": _sc_high_speed_unmarked,
  "blocked_fully": _sc_blocked_fully,
  "blocked_partially": _sc_blocked_partially,
  "stopped_car_in_lane": _sc_stopped_car_in_lane,
  "narrow_single_lane_yield": _sc_narrow_single_lane_yield,
  "false_alarm_clean_road": _sc_false_alarm_clean_road,
}


def _run_one_scenario(args: tuple[str, list[int], int, bool]) -> tuple[str, list[dict]]:
  name, seeds, n_per_seed, v7_enabled = args
  gen = SCENARIOS[name]
  rows = []
  for sd in seeds:
    for i in range(n_per_seed):
      sc = gen(np.random.default_rng([sd, i, sum((j + 1) * ord(c) for j, c in enumerate(name)) % 10000]))
      rows.append(drive_scene(sc, seed=sd * 1000 + i, v7_enabled=v7_enabled))
  return name, rows


def run_suite(seeds: list[int] = [0, 1, 2], n_per_seed: int = 15, v7_enabled: bool = False,
              only: str | None = None, workers: int = 8) -> dict:
  summary: dict[str, dict] = {}
  totals = {
    "runs": 0, "collisions": 0, "physically_impossible": 0, "edge_departures": 0,
    "false_brakes": 0, "harsh_brakes": 0, "time_stuck_s": 0.0,
    "jerks": [], "lat_as": [], "wrong_sides": [],
  }
  names = [name for name in SCENARIOS if not only or only in name]
  tasks = [(name, seeds, n_per_seed, v7_enabled) for name in names]
  if workers > 1 and len(tasks) > 1:
    with ProcessPoolExecutor(max_workers=min(workers, len(tasks))) as ex:
      results = list(ex.map(_run_one_scenario, tasks))
  else:
    results = [_run_one_scenario(task) for task in tasks]
  for name, rows in results:
    n = len(rows)
    col = sum(r["collision"] for r in rows)
    imp = sum(r["physically_impossible"] for r in rows)
    dep = sum(r["edge_departure"] for r in rows)
    fb = sum(r["false_brake"] for r in rows)
    hb = sum(r["harsh_brake"] for r in rows)
    min_gap_med = float(np.median([r["min_gap_m"] for r in rows]))
    min_gap_p05 = float(np.percentile([r["min_gap_m"] for r in rows], 5))
    ws_mean = float(np.mean([r["wrong_side_pct"] for r in rows]))
    p95_j = float(np.percentile([r["p95_jerk"] for r in rows], 95))
    max_la = float(np.max([r["max_lat_a"] for r in rows]))
    p95_lj = float(np.percentile([r["p95_lat_jerk"] for r in rows], 95))
    stuck_mean = float(np.mean([r["time_stuck_s"] for r in rows]))
    summary[name] = {
      "n": n,
      "collisions": col,
      "physically_impossible": imp,
      "avoidable_collisions": col - imp,
      "edge_departures": dep,
      "min_gap_med_m": round(min_gap_med, 2),
      "min_gap_p05_m": round(min_gap_p05, 2),
      "wrong_side_pct": round(ws_mean, 1),
      "false_brakes": fb,
      "harsh_brakes": hb,
      "p95_jerk": round(p95_j, 2),
      "max_lat_a": round(max_la, 2),
      "p95_lat_jerk": round(p95_lj, 2),
      "time_stuck_s": round(stuck_mean, 2),
    }
    totals["runs"] += n
    totals["collisions"] += col
    totals["physically_impossible"] += imp
    totals["edge_departures"] += dep
    totals["false_brakes"] += fb
    totals["harsh_brakes"] += hb
    totals["time_stuck_s"] += stuck_mean * n
    totals["jerks"].extend(r["p95_jerk"] for r in rows)
    totals["lat_as"].extend(r["max_lat_a"] for r in rows)
    totals["wrong_sides"].extend(r["wrong_side_pct"] for r in rows)

  return {
    "v7_enabled": v7_enabled,
    "seeds": seeds,
    "n_per_seed": n_per_seed,
    "totals": {
      "runs": totals["runs"],
      "collisions": totals["collisions"],
      "physically_impossible": totals["physically_impossible"],
      "avoidable_collisions": totals["collisions"] - totals["physically_impossible"],
      "edge_departures": totals["edge_departures"],
      "false_brakes": totals["false_brakes"],
      "harsh_brakes": totals["harsh_brakes"],
      "p95_jerk": round(float(np.percentile(totals["jerks"], 95)), 2) if totals["jerks"] else 0.0,
      "max_lat_a": round(float(np.max(totals["lat_as"])), 2) if totals["lat_as"] else 0.0,
      "mean_wrong_side_pct": round(float(np.mean(totals["wrong_sides"])), 1) if totals["wrong_sides"] else 0.0,
      "mean_time_stuck_s": round(totals["time_stuck_s"] / max(totals["runs"], 1), 2),
    },
    "scenarios": summary,
  }


def print_table(report: dict) -> None:
  t = report["totals"]
  print(f"=== Laneless Suite (v7_enabled={report['v7_enabled']}, runs={t['runs']}) ===")
  hdr = f"{'Scenario':<26} {'N':>3} {'Col':>4} {'Imp':>3} {'Dep':>4} {'GapM':>5} {'WS%':>5} {'FB':>3} {'HB':>3} {'p95J':>5} {'LatA':>5} {'Stuck':>5}"
  print(hdr)
  print("-" * len(hdr))
  for name, s in report["scenarios"].items():
    print(f"{name:<26} {s['n']:>3} {s['collisions']:>4} {s['physically_impossible']:>3} "
          f"{s['edge_departures']:>4} {s['min_gap_med_m']:>5.2f} {s['wrong_side_pct']:>5.1f} "
          f"{s['false_brakes']:>3} {s['harsh_brakes']:>3} {s['p95_jerk']:>5.2f} "
          f"{s['max_lat_a']:>5.2f} {s['time_stuck_s']:>5.2f}")
  print("-" * len(hdr))
  print(f"{'TOTAL/AGG':<26} {t['runs']:>3} {t['collisions']:>4} {t['physically_impossible']:>3} "
        f"{t['edge_departures']:>4} {'-':>5} {t['mean_wrong_side_pct']:>5.1f} "
        f"{t['false_brakes']:>3} {t['harsh_brakes']:>3} {t['p95_jerk']:>5.2f} "
        f"{t['max_lat_a']:>5.2f} {t['mean_time_stuck_s']:>5.2f}")


def main() -> None:
  ap = argparse.ArgumentParser()
  ap.add_argument("--seeds", default="0,1,2")
  ap.add_argument("--n-per-seed", type=int, default=15)
  ap.add_argument("--v7", action="store_true")
  ap.add_argument("--only", default=None)
  ap.add_argument("--workers", type=int, default=8)
  ap.add_argument("--out", type=Path, default=None)
  args = ap.parse_args()
  seeds = [int(x) for x in args.seeds.split(",") if x.strip()]
  report = run_suite(seeds=seeds, n_per_seed=args.n_per_seed, v7_enabled=args.v7, only=args.only, workers=args.workers)
  print_table(report)
  if args.out:
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
  main()
