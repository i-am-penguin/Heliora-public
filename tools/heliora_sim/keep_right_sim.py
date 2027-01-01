#!/usr/bin/env python3
"""Drives KeepRight on random unmarked roads: two-way streets, parked and oncoming cars, and places where it must do nothing.

The driving model is imitated as recorded drives show it (tools/heliora_road/README.md): it follows the road's direction
but hardly cares where between the edges it is. The edges have the noise, gaps and delay measured there too.
"""
from __future__ import annotations

import argparse
import json
from collections.abc import Callable
from dataclasses import dataclass, field
from types import SimpleNamespace

import numpy as np

from openpilot.selfdrive.controls.lib.keep_right import KeepRight
from openpilot.selfdrive.heliora.road_vision import DISTANCES, FOCAL, WIDTH

DT = 0.01
HALF_CAR = 0.99
VIEW = WIDTH / 2 / FOCAL   # m to the side per m ahead


@dataclass
class Road:
  """Offsets are from the middle of the road, right is positive."""
  width: float
  speed: float
  start: float
  curvature: float = 0.0
  parked: list[tuple[float, float, float, int]] = field(default_factory=list)  # from s, to s, m off the edge, side
  openings: list[tuple[float, float, int]] = field(default_factory=list)       # side streets: from s, to s, side
  oncoming: list[tuple[float, float]] = field(default_factory=list)            # s at the start, speed
  line_prob: float = 0.1
  model_pull: float = 0.0  # 1/s^2, towards where the model started

  def edge(self, s: np.ndarray, side: int, t: float) -> np.ndarray:
    room = np.full(len(s), self.width / 2)
    for start, end, depth, at in self.parked:
      if at == side:
        room[(s > start) & (s < end)] -= depth
    for start, end, at in self.openings:
      if at == side:
        room[(s > start) & (s < end)] = np.inf
    if side < 0:
      for start, speed in self.oncoming:
        room[np.abs(s - (start - speed * t)) < 3.0] = 0.6
    return room


def drive(road: Road, enabled: bool = True, duration: float = 25.0, seed: int = 0) -> dict:
  rng = np.random.default_rng(seed)
  keep = KeepRight(DT)
  s, d, heading, curvature = 0.0, road.start, 0.0, road.curvature
  desired = [curvature] * 20
  scans: list[tuple[float, np.ndarray, np.ndarray]] = []
  bias = rng.normal(0.0, 0.15, 2)
  log = []
  for i in range(int(duration / DT)):
    t = i * DT
    x = np.linspace(0.0, 60.0, 31)
    straighten = 1.5 * road.speed  # m, the model's path runs along the road again after this
    path = 0.5 * road.curvature * x ** 2 + heading * straighten * (1.0 - np.exp(-x / straighten))
    if i % 50 == 0:
      at = s + DISTANCES
      center = 0.5 * road.curvature * DISTANCES ** 2 - heading * DISTANCES - d
      sides = []
      for k, side in enumerate((-1, 1)):
        y = center + side * road.edge(at, side, t) + bias[k] + rng.normal(0.0, 0.25, len(at))
        y[(np.abs(y) > VIEW * DISTANCES) | (rng.random(len(at)) < 0.15)] = np.nan
        sides.append(y)
      scans.append((t, *sides))
    while scans and t - scans[0][0] >= 0.5:
      taken, left, right = scans.pop(0)
      keep.add_scan(DISTANCES, left, right, t - taken, road.speed, curvature)
    model = SimpleNamespace(position=SimpleNamespace(x=x, y=path), leadsV3=[], laneLineProbs=[0.0, road.line_prob, road.line_prob, 0.0],
                            roadEdges=[SimpleNamespace(x=x, y=path)] * 2, roadEdgeStds=[1.0, 1.0])  # the driving model is unsure
    model_curvature = road.curvature - 1.2 * heading / road.speed - road.model_pull * (d - road.start) / road.speed ** 2
    wanted = keep.update(model, i % 5 == 0, model_curvature, curvature, road.speed, True) if enabled else model_curvature
    desired.append(wanted)
    curvature += DT / 0.15 * (desired[-20] - curvature)
    heading += (curvature - road.curvature) * road.speed * DT
    s += road.speed * DT
    d += heading * road.speed * DT
    room = min(float(road.edge(np.array([s + ahead]), 1, t)[0]) for ahead in (-1.0, 2.0, 4.0))
    log.append((d, room - d - HALF_CAR, heading * road.speed, keep.moving))
  values = np.array(log, dtype=float)
  return {"end": float(values[-1, 0]), "moved": float(np.max(np.abs(values[:, 0] - road.start))),
          "min_right_gap": float(np.min(values[:, 1])), "max_sideways_speed": float(np.max(np.abs(values[:, 2]))),
          "left_of_middle": bool(values[-1, 0] < HALF_CAR - 0.35), "keep_right_share": float(np.mean(values[:, 3]))}


def two_way(rng: np.random.Generator) -> Road:
  width = float(rng.uniform(6.0, 10.0))
  return Road(width, float(rng.uniform(5.0, 16.0)), float(rng.uniform(-0.5, 0.5)), float(rng.uniform(-0.003, 0.003)),
              model_pull=float(rng.uniform(0.0, 0.05)))


def parked_cars(rng: np.random.Generator) -> Road:
  road = two_way(rng)
  road.width = float(rng.uniform(8.5, 11.0))
  s = float(rng.uniform(40.0, 80.0))
  while s < 500.0:
    length = float(rng.uniform(5.0, 40.0))
    road.parked.append((s, s + length, 2.0, int(rng.choice([-1, 1], p=[0.3, 0.7]))))
    s += length + float(rng.uniform(5.0, 60.0))
  return road


def oncoming(rng: np.random.Generator) -> Road:
  road = two_way(rng)
  road.oncoming = [(float(d), float(rng.uniform(5.0, 15.0))) for d in np.cumsum(rng.uniform(60.0, 200.0, 5))]
  return road


def side_streets(rng: np.random.Generator) -> Road:
  road = two_way(rng)
  road.openings = [(float(s), float(s) + 9.0, int(rng.choice([-1, 1]))) for s in np.cumsum(rng.uniform(40.0, 100.0, 6))]
  return road


def one_way_lane(rng: np.random.Generator) -> Road:
  """One lane between two kerbs, such as a slip road or a one-way side street."""
  road = two_way(rng)
  road.width = float(rng.uniform(3.4, 5.0))
  road.start = float(rng.uniform(-0.2, 0.2))
  return road


def open_area(rng: np.random.Generator) -> Road:
  """A yard, a wide junction or sand next to the road: an edge far away, or none."""
  road = two_way(rng)
  road.width = float(rng.uniform(16.0, 40.0))
  return road


def junction(rng: np.random.Generator) -> Road:
  road = two_way(rng)
  road.openings = [(-10.0, 1000.0, int(rng.choice([-1, 1])))]
  return road


def marked(rng: np.random.Generator) -> Road:
  road = two_way(rng)
  road.line_prob = 0.9
  return road


MOVES: dict[str, Callable[[np.random.Generator], Road]] = {f.__name__: f for f in (two_way, parked_cars, oncoming, side_streets)}
STAYS: dict[str, Callable[[np.random.Generator], Road]] = {f.__name__: f for f in (one_way_lane, open_area, junction, marked)}


def run(kind: str, n: int, enabled: bool = True, seed: int = 0) -> dict:
  build = {**MOVES, **STAYS}[kind]
  rows = [drive(build(np.random.default_rng([seed, i])), enabled, seed=i) for i in range(n)]
  return {"n": n, "ends_over_the_middle": sum(r["left_of_middle"] for r in rows), "moved_max_m": round(max(r["moved"] for r in rows), 2),
          "moved_over_0.3m": sum(r["moved"] > 0.3 for r in rows), "min_right_gap_m": round(min(r["min_right_gap"] for r in rows), 2),
          "max_sideways_speed": round(max(r["max_sideways_speed"] for r in rows), 2)}


def main() -> None:
  parser = argparse.ArgumentParser()
  parser.add_argument("--n", type=int, default=25)
  parser.add_argument("--seed", type=int, default=0)
  args = parser.parse_args()
  for kind in (*MOVES, *STAYS):
    print(kind)
    print("  before", json.dumps(run(kind, args.n, False, args.seed)))
    print("  after ", json.dumps(run(kind, args.n, True, args.seed)))


if __name__ == "__main__":
  main()
