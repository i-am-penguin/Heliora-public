#!/usr/bin/env python3
"""Procedural high-speed sudden-congestion scenes. Train and validation use different seeds.

Not the sealed holdout.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def _straight(length: float) -> list[list[float]]:
  xs = np.linspace(0.0, length, max(12, int(length / 40.0)))
  return [[float(x), 0.0] for x in xs]


def build_one(rng: np.random.Generator, split: str, index: int) -> dict:
  speed_kph = float(rng.uniform(100.0, 160.0))
  speed = speed_kph / 3.6
  duration = 16.0
  length = speed * duration + 180.0
  weather = str(rng.choice(["clear", "clear", "night", "rain"]))
  wet = weather == "rain"
  lead_decel = float(rng.uniform(1.5, 6.5))
  lead_gap = float(rng.uniform(70.0, 140.0))
  queue_gap = lead_gap + float(rng.uniform(35.0, 90.0))
  occlude = bool(rng.random() < 0.7)
  crest = bool(rng.random() < 0.45)
  lanes = str(rng.choice(["open", "partial", "blocked"]))
  shoulder = bool(rng.random() < 0.5)
  tail = bool(rng.random() < 0.75)
  # A late crest reveal with both lanes blocked and no shoulder is not solvable
  # at these speeds, so keep that combination escapable or visible earlier.
  if lanes == "blocked" and not shoulder:
    crest = False
  reveal_s = float(rng.uniform(40.0, 110.0)) if crest else None
  if lanes == "blocked" and not shoulder:
    queue_gap = max(queue_gap, speed * 0.20 + (speed ** 2) / (2.0 * 3.2) + 55.0)

  # Lead holds speed, then brakes at the chosen deceleration. If occluding, it
  # stays centered until the queue is close, then cuts out.
  t_brake = float(rng.uniform(1.2, 2.8))
  lead_y = 0.05 if occlude else 1.35
  cut_t = t_brake + float(rng.uniform(1.4, 2.6)) if occlude else duration
  lead_v_end = max(0.0, speed - lead_decel * max(0.0, duration - t_brake))
  agents = [{
    "id": "lead",
    "t": [0.0, t_brake, cut_t, duration],
    "x": [lead_gap, lead_gap + speed * t_brake,
          lead_gap + speed * t_brake + max(4.0, speed - 0.5 * lead_decel * (cut_t - t_brake)) * (cut_t - t_brake),
          lead_gap + speed * duration * 0.55],
    "y": [lead_y, lead_y, 3.7 if occlude else lead_y, 3.7 if occlude else lead_y],
    "yaw": [0, 0, 0, 0],
    "v": [speed, speed, max(2.0, speed - lead_decel * (cut_t - t_brake)), lead_v_end],
    "kind": "car", "length_m": 4.7, "width_m": 1.9, "reactive": False,
  }]
  for i, extra in enumerate((0.0, 16.0, 32.0)):
    q = {
      "id": f"queue{i}",
      "t": [0.0, duration],
      "x": [queue_gap + extra, queue_gap + extra],
      "y": [0.0, 0.0],
      "yaw": [0, 0],
      "v": [0.0, 0.0],
      "kind": "car", "length_m": 4.6, "width_m": 1.9, "reactive": False,
    }
    if reveal_s is not None:
      q["reveal_s"] = reveal_s
    agents.append(q)
  if lanes in ("partial", "blocked"):
    agents.append({
      "id": "left_block",
      "t": [0.0, duration],
      "x": [queue_gap - 8.0, queue_gap - 8.0],
      "y": [3.65, 3.65],
      "yaw": [0, 0], "v": [0.0 if lanes == "blocked" else speed * 0.4, 0.0 if lanes == "blocked" else speed * 0.4],
      "kind": "car", "length_m": 4.8, "width_m": 2.0, "reactive": False,
    })
  if lanes == "blocked":
    agents.append({
      "id": "right_block",
      "t": [0.0, duration],
      "x": [queue_gap + 6.0, queue_gap + 6.0],
      "y": [-3.65, -3.65],
      "yaw": [0, 0], "v": [0.0, 0.0],
      "kind": "car", "length_m": 4.8, "width_m": 2.0, "reactive": False,
    })
  if tail:
    tail_gap = float(rng.uniform(18.0, 36.0))
    agents.append({
      "id": "tail",
      "t": [0.0, duration],
      "x": [-tail_gap, -tail_gap + (speed + 2.0) * duration],
      "y": [0.0, 0.0],
      "yaw": [0, 0],
      "v": [speed + 2.0, speed + 2.0],
      "kind": "car", "length_m": 4.6, "width_m": 1.9, "reactive": False,
      "yield_delay_s": float(rng.uniform(0.7, 1.4)),
      "yield_decel": float(rng.uniform(2.6, 3.6)),
    })

  return {
    "name": f"{split}_congestion_{index:02d}",
    "scene_id": f"{split}_congestion_{index:02d}",
    "source": f"congestion_{split}",
    "duration_s": duration,
    "centerline": _straight(length),
    "ego_t": [0.0, duration],
    "ego_xy": [[0.0, 0.0], [speed * duration, 0.0]],
    "ego_yaw": [0.0, 0.0],
    "ego_v": [speed, speed],
    "v_cruise_kph": speed_kph,
    "reactive": False,
    "weather": "night" if weather == "night" else ("rain" if wet else "clear"),
    "wet": wet,
    "line_prob": 0.45 if weather != "clear" else 0.9,
    "perception_noise_m": 0.10 if weather != "clear" else 0.0,
    "shoulder_available": shoulder,
    "evasive_lane_change": True,
    "tags": [split, "congestion", weather, lanes],
    "agents": agents,
  }


def write_split(out: Path, split: str, seed: int, n: int) -> int:
  out.mkdir(parents=True, exist_ok=True)
  rng = np.random.default_rng(seed)
  for i in range(n):
    spec = build_one(rng, split, i)
    (out / f"{spec['name']}.json").write_text(json.dumps(spec))
  return n


def main() -> int:
  p = argparse.ArgumentParser()
  p.add_argument("--out", default="/tmp/heliora_congestion")
  p.add_argument("--train", type=int, default=24)
  p.add_argument("--validation", type=int, default=16)
  args = p.parse_args()
  root = Path(args.out)
  n_train = write_split(root / "train", "train", 44021, args.train)
  n_val = write_split(root / "validation", "validation", 91007, args.validation)
  print(json.dumps({"train": n_train, "validation": n_val, "root": str(root)}))
  return 0


if __name__ == "__main__":
  raise SystemExit(main())
