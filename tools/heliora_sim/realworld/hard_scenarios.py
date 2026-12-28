#!/usr/bin/env python3
"""Own hard train/validation scenarios. Not the sealed holdout."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

CATEGORIES = [
  "cut_in",
  "occluded_pedestrian",
  "child_dart",
  "stalled_beyond_curve",
  "roundabout_merge",
  "night_faded_glare",
  "sandstorm",
  "unmarked_bump",
  "wrong_way",
  "debris",
  "emergency_vehicle",
  "motorcycle_split",
  "chain_braking",
  "adversarial_agent",
  "mount_tilt",
  "highway_exit",
  "gantry",
  "highway_phantom_jam",
  "highway_phantom_night_wet",
  "highway_blocked_lanes",
  "highway_shoulder_escape",
]


def _straight(length: float = 280.0, y: float = 0.0) -> list[list[float]]:
  xs = np.linspace(0.0, length, 19)
  return [[float(x), float(y)] for x in xs]


def _curve(radius: float = 40.0, arc: float = 80.0) -> list[list[float]]:
  pts = [[float(x), 0.0] for x in np.linspace(0.0, 95.0, 20)]
  # Ease curvature in and out so the polyline joint is not a curvature spike.
  n = 36
  for i in range(1, n + 1):
    u = i / n
    ease = u * u * (3.0 - 2.0 * u)
    a = (arc / radius) * ease
    pts.append([95.0 + radius * np.sin(a), radius * (1.0 - np.cos(a))])
  end = pts[-1]
  heading = arc / radius
  for k in range(1, 14):
    pts.append([end[0] + 10.0 * k * np.cos(heading), end[1] + 10.0 * k * np.sin(heading)])
  return pts


def _ego(speed: float, duration: float = 8.0, centerline: list[list[float]] | None = None) -> dict:
  pts = centerline or _straight()
  # Sample the logged ego along the road so curved scenes stay on the path.
  dist = speed * duration
  xy = [pts[0]]
  acc = 0.0
  for a, b in zip(pts, pts[1:]):
    seg = float(np.hypot(b[0] - a[0], b[1] - a[1]))
    if acc + seg >= dist:
      u = (dist - acc) / max(seg, 1e-6)
      xy.append([a[0] + u * (b[0] - a[0]), a[1] + u * (b[1] - a[1])])
      break
    acc += seg
    xy.append(b)
  return {
    "duration_s": duration,
    "ego_t": [0.0, duration],
    "ego_xy": [xy[0], xy[-1]] if len(xy) >= 2 else [pts[0], pts[-1]],
    "ego_yaw": [0.0, 0.0],
    "ego_v": [speed, speed],
  }


def _agent(aid: str, t, x, y, v, kind="car", length=4.6, width=1.9, reactive=True) -> dict:
  n = len(t)
  return {
    "id": aid, "t": list(t), "x": list(x), "y": list(y),
    "yaw": [0.0] * n, "v": [v] * n if np.isscalar(v) else list(v),
    "kind": kind, "length_m": length, "width_m": width, "reactive": reactive,
    "yield_delay_s": 0.0, "yield_decel": 4.0,
  }


def build_one(category: str, split: str, seed: int) -> dict:
  rng = np.random.default_rng(seed)
  speed = float(rng.uniform(12.0, 28.0))
  center = _straight()
  duration = 8.0
  base = _ego(speed, duration=duration, centerline=center)
  base["centerline"] = center
  base.update({
    "name": f"{split}_{category}_{seed}",
    "scene_id": f"{split}_{category}_{seed}",
    "source": f"hard_{split}",
    "centerline": center,
    "agents": [],
    "reactive": True,
    "weather": "clear",
    "line_prob": 0.95,
    "cut_in": False,
    "speed_bump": False,
    "perception_noise_m": 0.0,
    "tags": [category, split],
  })
  t = [0.0, 8.0]
  if category == "cut_in":
    base["cut_in"] = True
    base["agents"] = [_agent("cut", t, [18.0, 18.0 + speed * 8], [3.4, 3.4], speed + 1.5)]
  elif category == "occluded_pedestrian":
    base["agents"] = [_agent("ped", [2.5, 5.0], [28.0, 28.0], [-4.5, 0.2], 1.4, "pedestrian", 0.6, 0.6, reactive=False)]
  elif category == "child_dart":
    base["agents"] = [_agent("child", [3.0, 4.2], [22.0, 22.0], [-3.2, 0.1], 2.2, "pedestrian", 0.5, 0.5, reactive=False)]
  elif category == "stalled_beyond_curve":
    base["centerline"] = _curve()
    base.update(_ego(speed, centerline=base["centerline"]))
    stall = base["centerline"][min(36, len(base["centerline"]) - 1)]
    base["agents"] = [_agent("stall", t, [stall[0], stall[0]], [stall[1], stall[1]], 0.0, reactive=False)]
  elif category == "roundabout_merge":
    base["centerline"] = _curve(radius=28.0, arc=90.0)
    base.update(_ego(speed, centerline=base["centerline"]))
    base["agents"] = [_agent("merge", t, [24.0, 50.0], [6.0, 1.0], speed)]
  elif category == "night_faded_glare":
    base["weather"] = "night"
    base["line_prob"] = 0.08
    base["perception_noise_m"] = 0.16
  elif category == "sandstorm":
    base["weather"] = "sandstorm"
    base["line_prob"] = 0.12
    base["perception_noise_m"] = 0.2
    base["agents"] = [_agent("lead", t, [32.0, 32.0 + (speed - 4) * 8], [0.1, 0.1], max(4.0, speed - 4))]
  elif category == "unmarked_bump":
    base["speed_bump"] = True
    base["v_cruise_kph"] = min(110.0, speed * 3.6 + 20.0)
  elif category == "wrong_way":
    # Closing speed is ego + oncoming. Start far enough that a prompt brake can stop short.
    base["agents"] = [_agent("wrong", t, [265.0, 265.0 - 8.0 * 8.0], [0.2, 0.2], -8.0, reactive=False)]
  elif category == "debris":
    base["agents"] = [_agent("debris", t, [120.0, 120.0], [0.3, 0.3], 0.0, "car", 1.2, 1.0, reactive=False)]
  elif category == "emergency_vehicle":
    base["agents"] = [_agent("ev", t, [-8.0, 40.0], [3.3, 3.3], speed + 6.0)]
  elif category == "motorcycle_split":
    base["agents"] = [_agent("moto", t, [-6.0, 30.0], [1.3, 1.1], speed + 3.0, "cyclist", 2.1, 0.8)]
  elif category == "chain_braking":
    base["agents"] = [
      _agent("lead1", [0.0, 2.5, 8.0], [48.0, 62.0, 66.0], [0.0, 0.0, 0.0], [speed - 2.0, 6.0, 3.0], reactive=False),
      _agent("lead2", [0.0, 2.5, 8.0], [64.0, 76.0, 80.0], [0.1, 0.1, 0.1], [speed - 1.0, 7.0, 4.0], reactive=False),
    ]
  elif category == "adversarial_agent":
    base["agents"] = [_agent("adv", t, [20.0, 24.0], [2.8, -0.4], speed + 2.0)]
    base["cut_in"] = True
  elif category == "mount_tilt":
    base["mount"] = {"pitch_deg": 12.0, "yaw_deg": 5.0, "lateral_offset_m": 0.15}
  elif category == "highway_exit":
    base["centerline"] = _curve(radius=90.0, arc=50.0)
    base.update(_ego(speed, centerline=base["centerline"]))
    base["v_cruise_kph"] = 100.0
  elif category == "gantry":
    base["line_prob"] = 0.4
    base["agents"] = [_agent("lead", t, [45.0, 55.0], [0.0, 0.0], speed - 2.0)]
  elif category.startswith("highway_phantom") or category in ("highway_blocked_lanes", "highway_shoulder_escape"):
    _fill_highway_jam(base, category, split, rng)
  return base


def _fill_highway_jam(base: dict, category: str, split: str, rng) -> None:
  """140 km/h phantom jam. Train and validation use the split name already in the seed."""
  del split
  speed = 140.0 / 3.6
  duration = 14.0
  center = _straight(length=900.0)
  base.update(_ego(speed, duration=duration, centerline=center))
  base["centerline"] = center
  base["duration_s"] = duration
  base["v_cruise_kph"] = 140.0
  base["evasive_lane_change"] = True
  lead_s = float(rng.uniform(95.0, 115.0))
  queue_s = float(rng.uniform(300.0, 330.0))
  swerve_t = float(rng.uniform(3.2, 4.0))
  # Lead holds the lane, then swerves out and reveals the stopped queue.
  lead = _agent(
    "lead", [0.0, swerve_t, swerve_t + 1.3, duration],
    [lead_s, lead_s + speed * swerve_t, lead_s + speed * (swerve_t + 1.3), lead_s + speed * duration],
    [1.45, 1.45, 3.7, 3.7], speed, reactive=False,
  )
  queue = [
    _agent("queue0", [0.0, duration], [queue_s, queue_s], [0.05, 0.05], 0.0, reactive=False),
    _agent("queue1", [0.0, duration], [queue_s + 14.0, queue_s + 14.0], [0.0, 0.0], 0.0, reactive=False),
    _agent("queue2", [0.0, duration], [queue_s + 28.0, queue_s + 28.0], [-0.05, -0.05], 0.0, reactive=False),
  ]
  tail = _agent("tail", [0.0, duration], [-32.0, -32.0 + (speed + 2.5) * duration], [0.0, 0.0], speed + 2.5, reactive=False)
  tail["yield_delay_s"] = 1.1
  tail["yield_decel"] = 3.2
  agents = [lead, *queue, tail]
  if category == "highway_phantom_night_wet":
    base["weather"] = "night"
    base["wet"] = True
    base["line_prob"] = 0.35
    base["perception_noise_m"] = 0.12
  elif category == "highway_blocked_lanes":
    # Both adjacent lanes occupied through the conflict, so the escape gap is not verified.
    agents.append(_agent("block_l", [0.0, duration], [40.0, 40.0 + speed * duration], [3.65, 3.65], speed, reactive=False))
    agents.append(_agent("block_r", [0.0, duration], [20.0, 20.0 + speed * duration], [-3.65, -3.65], speed - 1.0, reactive=False))
    base["evasive_lane_change"] = True
  elif category == "highway_shoulder_escape":
    agents.append(_agent("block_l", [0.0, duration], [30.0, 30.0 + speed * duration], [3.65, 3.65], speed, reactive=False))
    base["weather"] = "rain"
    base["wet"] = True
  else:
    # Left lane partly blocked far ahead; right lane has a usable gap beside ego.
    agents.append(_agent("block_l", [0.0, duration], [queue_s - 10.0, queue_s - 10.0], [3.65, 3.65], 0.0, reactive=False))
  base["agents"] = agents


def write_split(out_dir: Path, split: str, seed0: int) -> int:
  out_dir.mkdir(parents=True, exist_ok=True)
  n = 0
  for i, cat in enumerate(CATEGORIES):
    spec = build_one(cat, split, seed0 + i * 17)
    (out_dir / f"{spec['name']}.json").write_text(json.dumps(spec))
    n += 1
  return n


def main() -> int:
  p = argparse.ArgumentParser()
  p.add_argument("--out", default="/tmp/heliora_hard_specs")
  args = p.parse_args()
  root = Path(args.out)
  n_train = write_split(root / "train", "train", 1103)
  n_val = write_split(root / "validation", "validation", 2909)
  print(json.dumps({"train": n_train, "validation": n_val, "root": str(root)}))
  return 0


if __name__ == "__main__":
  raise SystemExit(main())
