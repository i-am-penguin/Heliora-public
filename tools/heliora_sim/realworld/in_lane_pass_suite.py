#!/usr/bin/env python3
"""Randomized stopped cars that are partly in the lane. Not the sealed holdout.

Only what the car can do is scored: there is no lane-change escape. The car follows a shift about 1.5 s late here, and
about 1 s late with the real model on recorded footage.
"""
from __future__ import annotations

import argparse
import json
import os
from collections.abc import Callable
from multiprocessing import Pool

import numpy as np

from tools.heliora_sim.branch_hooks import load_branch_stack
from tools.heliora_sim.physics import DEFAULT_LANE_WIDTH_M
from tools.heliora_sim.realworld.closed_loop import RealRunSpec, run_real_scene
from tools.heliora_sim.realworld.scene import AgentTrack, RealScene

_STACK = None


def _agent(name: str, start: float, end: float, side: float, speed: float, duration: float) -> AgentTrack:
  return AgentTrack(name, np.array([0.0, duration]), np.array([start, end]), np.array([side, side]), np.zeros(2), np.array([speed, speed]))


def _spec(name: str, rng: np.random.Generator, busy: bool, sight: tuple[float, float] | None) -> RealRunSpec:
  speed = float(rng.uniform(14.0, 33.0))
  duration = 14.0
  direction = float(rng.choice([-1.0, 1.0]))
  distance = speed * float(rng.uniform(5.0, 7.0))
  stopped = _agent("stopped", distance, distance, direction * float(rng.uniform(1.5, 2.7)), 0.0, duration)
  if sight is not None:
    stopped.reveal_s = distance - speed * float(rng.uniform(*sight))
  agents = [stopped]
  if busy:
    agents.append(_agent("beside", 0.0, speed * duration, -direction * DEFAULT_LANE_WIDTH_M, speed, duration))
  x = np.linspace(0.0, speed * duration + 100.0, 8)
  scene = RealScene(name, "in_lane_pass", duration, np.column_stack((x, np.zeros_like(x))), ego_t=np.array([0.0, duration]),
                    ego_xy=np.array([[0.0, 0.0], [4.0, 0.0]]), ego_yaw=np.zeros(2), ego_v=np.array([speed, speed]), agents=agents)
  return RealRunSpec(scene, name, duration_s=duration, reactive=False, use_video=False, v_cruise_kph=speed * 3.6,
                     allow_lane_change_escape=False)


KINDS: dict[str, Callable[[str, np.random.Generator], RealRunSpec]] = {
  "next_lane_empty": lambda name, rng: _spec(name, rng, False, None),
  "next_lane_busy": lambda name, rng: _spec(name, rng, True, None),
  "seen_late": lambda name, rng: _spec(name, rng, False, (1.5, 3.0)),
}


def build(kind: str, index: int, seed: int = 0) -> RealRunSpec:
  rng = np.random.default_rng([seed, list(KINDS).index(kind), index])
  return KINDS[kind](f"{kind}_{index}", rng)


def _init_worker(without_pass: bool) -> None:
  global _STACK
  _STACK = load_branch_stack()
  if without_pass:
    _STACK.in_lane_pass_cls = None


def _run(job: tuple[str, int, int]) -> dict:
  kind, index, seed = job
  assert _STACK is not None
  return {"kind": kind, **run_real_scene(build(kind, index, seed), _STACK)}


def summarize(rows: list[dict]) -> dict:
  return {
    "n": len(rows),
    "collisions": sum(r["collisions"] for r in rows),
    "lane_departures": sum(r["lane_departures"] for r in rows),
    "harsh_brakes": sum(r["harsh_brakes"] for r in rows),
    "clearance_p10_m": round(float(np.percentile([r["min_gap_m"] for r in rows], 10)), 2),
    "clearance_median_m": round(float(np.median([r["min_gap_m"] for r in rows])), 2),
    "lat_dev_max_m": max(r["lat_dev_max_m"] for r in rows),
  }


def run(n_each: int, seed: int = 0, without_pass: bool = False, workers: int | None = None) -> dict:
  jobs = [(kind, i, seed) for kind in KINDS for i in range(n_each)]
  with Pool(workers or os.cpu_count(), initializer=_init_worker, initargs=(without_pass,)) as pool:
    rows = pool.map(_run, jobs, chunksize=2)
  return {"summary": {kind: summarize([r for r in rows if r["kind"] == kind]) for kind in KINDS}, "rows": rows}


def main() -> int:
  p = argparse.ArgumentParser()
  p.add_argument("--n-each", type=int, default=40)
  p.add_argument("--seed", type=int, default=0)
  p.add_argument("--without-pass", action="store_true", help="turn the in-lane pass off, for a before and after")
  p.add_argument("--workers", type=int)
  p.add_argument("--out", default="")
  args = p.parse_args()
  report = run(args.n_each, args.seed, args.without_pass, args.workers)
  for kind, summary in report["summary"].items():
    print(kind, json.dumps(summary))
  if args.out:
    with open(args.out, "w") as f:
      json.dump(report, f, indent=2)
  return 0


if __name__ == "__main__":
  raise SystemExit(main())
