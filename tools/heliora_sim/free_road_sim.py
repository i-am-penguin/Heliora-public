#!/usr/bin/env python3
"""Drives FreeRoadSpeed along unmarked roads with tight gaps, blocked roads and oncoming cars.

The car keeps its line and its set speed, and nothing else brakes: the driving model is made blind to what is on the road.
The road edges have the noise, gaps, delay and two looks a second of the real ones (tools/heliora_road/README.md).
"""
from __future__ import annotations

import argparse
import json
from collections.abc import Callable
from dataclasses import dataclass, field
from types import SimpleNamespace

import numpy as np

from openpilot.selfdrive.controls.lib.free_road_speed import FreeRoadSpeed
from openpilot.selfdrive.heliora.road_vision import DISTANCES

DT = 0.05
NOSE = 1.5       # m from the camera to the bumper
HALF_CAR = 1.05  # m, with a mirror


@dataclass
class Thing:
  """Something on the road: where its near end is, its speed along the road and the part of the road it takes."""
  s: float
  left: float
  right: float
  length: float = 5.0
  speed: float = 0.0
  until: float = 1e9  # s, then it leaves
  yields: bool = False


@dataclass
class Scene:
  """Offsets are from the car's line, right is positive."""
  speed: float
  left: float = -4.0
  right: float = 2.3
  things: list[Thing] = field(default_factory=list)
  line_prob: float = 0.1
  ends_at: float = 1e9   # the road only looks as if it ends here
  false_looks: float = 0.0


def look(scene: Scene, s: float, t: float, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray, float, bool]:
  left = scene.left + rng.normal(0.0, 0.25, len(DISTANCES))
  right = scene.right + rng.normal(0.0, 0.25, len(DISTANCES))
  clear_to, blocked_by_object, blocked = 0.0, False, False
  wrong = rng.random() < scene.false_looks
  for i, distance in enumerate(DISTANCES):
    at = s + distance
    thing = next((o for o in scene.things if t < o.until and o.s <= at < o.s + o.length), None)
    if (thing is not None and thing.left < 0.0 < thing.right) or at > scene.ends_at or (wrong and distance > 12.0):
      blocked_by_object = blocked_by_object or (not blocked and (thing is not None or wrong))
      blocked = True
    elif thing is not None and thing.right <= 0.0:
      left[i] = max(left[i], thing.right)
    elif thing is not None:
      right[i] = min(right[i], thing.left)
    if blocked:
      left[i] = right[i] = np.nan
    else:
      clear_to = float(distance)
  missing = rng.random(len(DISTANCES)) < 0.15
  left[missing] = np.nan
  return left, right, clear_to, blocked_by_object


def drive(scene: Scene, enabled: bool = True, duration: float = 40.0, seed: int = 0) -> dict:
  rng = np.random.default_rng(seed)
  planner = FreeRoadSpeed(DT)
  s, v, a = 0.0, scene.speed, 0.0
  scans: list[tuple] = []
  model = SimpleNamespace(laneLineProbs=[0.0, scene.line_prob, 0.0, 0.0], leadsV3=[],
                          position=SimpleNamespace(x=np.linspace(0.0, 100.0, 33), y=np.zeros(33)))
  hit_speed, hardest, slowest, beside = 0.0, 0.0, v, 0.0
  for i in range(int(duration / DT)):
    t = i * DT
    for thing in scene.things:
      if thing.yields and thing.s - s - NOSE < 25.0:
        thing.speed = min(0.0, thing.speed + 2.5 * DT)
      thing.s += thing.speed * DT
    if i % 10 == 0:
      scans.append((t, *look(scene, s, t, rng)))
    while scans and t - scans[0][0] >= 0.5:
      taken, *edges = scans.pop(0)
      planner.add_scan(DISTANCES, *edges, t - taken, v)
    limit = planner.update(model, v) if enabled else 10.0
    wanted = min(limit, float(np.clip(0.5 * (scene.speed - v), -1.0, 1.2)))
    if planner.should_stop:
      wanted = min(wanted, -0.5)
    a += DT / 0.3 * (wanted - a)
    v = max(0.0, v + a * DT)
    s += v * DT
    hardest, slowest = min(hardest, a), min(slowest, v)
    for thing in scene.things:
      near = thing.s
      if t < thing.until and near < s + NOSE < near + thing.length:
        if thing.left < HALF_CAR and thing.right > -HALF_CAR:
          hit_speed = max(hit_speed, v - thing.speed if v > 0.1 else 0.0)
        else:
          beside = max(beside, v)
  return {"distance": s, "end_speed": v, "hit_speed": hit_speed, "hardest": hardest, "slowest": slowest, "beside": beside}


def tight_gap(rng: np.random.Generator) -> Scene:
  """A parked car on each side with 2.5 to 3 m in between."""
  s, gap = float(rng.uniform(60.0, 120.0)), float(rng.uniform(2.5, 3.0))
  return Scene(float(rng.uniform(7.0, 13.0)), things=[Thing(s, -4.0, -gap / 2, 12.0), Thing(s, gap / 2, 2.3, 12.0)])


def blocked_road(rng: np.random.Generator) -> Scene:
  """A van stands across the road and leaves after a while."""
  return Scene(float(rng.uniform(5.0, 12.0)), things=[Thing(float(rng.uniform(60.0, 120.0)), -3.0, 2.0, 6.0, until=float(rng.uniform(20.0, 30.0)))])


def oncoming_narrow(rng: np.random.Generator) -> Scene:
  """An oncoming car on a road with no room for both. Its driver brakes as well, at 2.5 m/s^2 from 25 m before the two meet."""
  return Scene(float(rng.uniform(5.0, 9.0)), left=-2.2, right=1.8,
               things=[Thing(float(rng.uniform(90.0, 160.0)), -2.0, 0.5, 4.5, -float(rng.uniform(3.0, 6.0)), until=30.0, yields=True)])


def sand(rng: np.random.Generator) -> Scene:
  """The road goes on, but sand or a shadow makes it look as if it ended."""
  return Scene(float(rng.uniform(6.0, 12.0)), ends_at=float(rng.uniform(80.0, 140.0)))


def wide_road(rng: np.random.Generator) -> Scene:
  """Two-way road with parked cars on the right and oncoming cars on their own side."""
  things = [Thing(float(s), 1.6, 2.3, 5.0) for s in np.cumsum(rng.uniform(15.0, 50.0, 8))]
  things += [Thing(float(s), -4.8, -2.9, 4.5, -8.0) for s in np.cumsum(rng.uniform(60.0, 150.0, 5))]
  return Scene(float(rng.uniform(7.0, 12.0)), left=-4.8, things=things)


def single_bad_looks(rng: np.random.Generator) -> Scene:
  return Scene(float(rng.uniform(7.0, 12.0)), false_looks=0.1)


def marked_road(rng: np.random.Generator) -> Scene:
  scene = tight_gap(rng)
  scene.line_prob = 0.9
  return scene


SCENES: dict[str, Callable[[np.random.Generator], Scene]] = {f.__name__: f for f in (
  tight_gap, blocked_road, oncoming_narrow, sand, wide_road, single_bad_looks, marked_road)}


def run(kind: str, n: int, enabled: bool = True, seed: int = 0) -> dict:
  scenes = [SCENES[kind](np.random.default_rng([seed, i])) for i in range(n)]
  rows = [drive(scene, enabled, seed=i) for i, scene in enumerate(scenes)]
  return {"n": n, "crashes": sum(bool(r["hit_speed"] > 0.0) for r in rows), "fastest_crash": round(float(max(r["hit_speed"] for r in rows)), 1),
          "fastest_beside": round(float(max(r["beside"] for r in rows)), 1), "median_beside": round(float(np.median([r["beside"] for r in rows])), 1),
          "hardest_braking": round(float(min(r["hardest"] for r in rows)), 2),
          "slowed_over_1_mps": sum(bool(r["slowest"] < scene.speed - 1.0) for r, scene in zip(rows, scenes, strict=True)),
          "stopped": sum(bool(r["slowest"] < 0.1) for r in rows), "driving_at_the_end": sum(bool(r["end_speed"] > 3.0) for r in rows)}


def main() -> None:
  parser = argparse.ArgumentParser()
  parser.add_argument("--n", type=int, default=40)
  args = parser.parse_args()
  for kind in SCENES:
    print(kind)
    print("  before", json.dumps(run(kind, args.n, False)))
    print("  after ", json.dumps(run(kind, args.n)))


if __name__ == "__main__":
  main()
