#!/usr/bin/env python3
"""Randomized lane-keeping runs. Not the sealed holdout.

Curves are driven with the car's own CurveSpeed instead of the simulator's extra curve braking, so a curve the
car would enter too fast shows up as a lane departure.
"""
from __future__ import annotations

import argparse
import json
import math
import os
from collections import defaultdict
from collections.abc import Callable
from multiprocessing import Pool

import numpy as np

from tools.heliora_sim.branch_hooks import load_branch_stack
from tools.heliora_sim.realworld.closed_loop import RealRunSpec, run_real_scene
from tools.heliora_sim.realworld.scene import RealScene

STEP_M = 4.0
_STACK = None


def road(pieces: list[tuple[float, float]], transition_m: float) -> list[list[float]]:
  """Centerline through (length m, curvature 1/m) pieces, with linear transitions between them."""
  ends = np.cumsum([length for length, _ in pieces])
  knots_s, knots_k = [0.0], [pieces[0][1]]
  for end, (_, k0), (_, k1) in zip(ends[:-1], pieces[:-1], pieces[1:], strict=True):
    knots_s += [end - transition_m / 2, end + transition_m / 2]
    knots_k += [k0, k1]
  s = np.arange(0.0, ends[-1], STEP_M)
  heading = np.concatenate(([0.0], np.cumsum(np.interp(s[:-1] + STEP_M / 2, knots_s, knots_k) * STEP_M)))
  x = np.concatenate(([0.0], np.cumsum(np.cos(heading[:-1]) * STEP_M)))
  y = np.concatenate(([0.0], np.cumsum(np.sin(heading[:-1]) * STEP_M)))
  return np.column_stack((x, y)).tolist()


def scene(name: str, centerline: list[list[float]], speed: float, duration: float) -> RealScene:
  return RealScene(
    scene_id=name, source="lane_keeping", duration_s=duration, centerline_xy=np.array(centerline),
    ego_t=np.array([0.0, duration]), ego_xy=np.array([centerline[0], centerline[1]]),
    ego_yaw=np.zeros(2), ego_v=np.array([speed, speed]), agents=[],
  )


def _curve_spec(name: str, pieces: list[tuple[float, float]], transition: float, speed: float) -> RealRunSpec:
  duration = 14.0
  pieces = pieces + [(speed * duration, 0.0)]
  return RealRunSpec(scene(name, road(pieces, transition), speed, duration), name, duration_s=duration,
                     reactive=False, use_video=False, v_cruise_kph=speed * 3.6, car_curve_speed=True)


def tight_curve(name: str, rng: np.random.Generator) -> RealRunSpec:
  """A bend too tight for the cruise speed, as on an exit ramp."""
  speed = float(rng.uniform(18.0, 33.0))
  k = float(rng.uniform(3.0, 6.0)) / speed ** 2 * float(rng.choice([-1, 1]))
  return _curve_spec(name, [(speed * float(rng.uniform(4.0, 7.0)), 0.0), (float(rng.uniform(80.0, 200.0)), k)],
                     float(rng.uniform(30.0, 70.0)), speed)


def fast_curve(name: str, rng: np.random.Generator) -> RealRunSpec:
  """A highway bend that is safe at the cruise speed."""
  speed = float(rng.uniform(22.0, 38.0))
  k = float(rng.uniform(1.2, 2.3)) / speed ** 2 * float(rng.choice([-1, 1]))
  return _curve_spec(name, [(speed * 3.0, 0.0), (speed * 5.0, k)], float(rng.uniform(40.0, 90.0)), speed)


def s_curve(name: str, rng: np.random.Generator) -> RealRunSpec:
  speed = float(rng.uniform(20.0, 34.0))
  k = float(rng.uniform(1.2, 2.3)) / speed ** 2 * float(rng.choice([-1, 1]))
  return _curve_spec(name, [(speed * 3.0, 0.0), (speed * 3.0, k), (speed * 3.0, -k)], float(rng.uniform(50.0, 90.0)), speed)


def _with_crest(spec: RealRunSpec, rng: np.random.Generator, speed: float) -> RealRunSpec:
  start = speed * float(rng.uniform(2.5, 5.0))
  spec.crest = (start, start + speed * float(rng.uniform(1.0, 3.0)))
  spec.crest_drift_mps2 = float(rng.uniform(0.5, 1.5) * rng.choice([-1, 1]))
  spec.crest_sight_m = speed * float(rng.uniform(0.0, 3.0))
  return spec


def crest_straight(name: str, rng: np.random.Generator) -> RealRunSpec:
  speed = float(rng.uniform(18.0, 38.0))
  return _with_crest(_curve_spec(name, [(speed * 3.0, 0.0)], 1.0, speed), rng, speed)


def crest_curve(name: str, rng: np.random.Generator) -> RealRunSpec:
  """The road bends while the crest hides it."""
  speed = float(rng.uniform(18.0, 34.0))
  k = float(rng.uniform(0.6, 1.8)) / speed ** 2 * float(rng.choice([-1, 1]))
  spec = _curve_spec(name, [(speed * 3.5, 0.0), (speed * 6.0, k)], float(rng.uniform(40.0, 90.0)), speed)
  return _with_crest(spec, rng, speed)


KINDS: dict[str, Callable[[str, np.random.Generator], RealRunSpec]] = {
  "tight_curve": tight_curve,
  "fast_curve": fast_curve,
  "s_curve": s_curve,
  "crest_straight": crest_straight,
  "crest_curve": crest_curve,
}


def build(kind: str, index: int, seed: int = 0) -> RealRunSpec:
  rng = np.random.default_rng([seed, list(KINDS).index(kind), index])
  return KINDS[kind](f"{kind}_{index}", rng)


def _init_worker() -> None:
  global _STACK
  _STACK = load_branch_stack()


def _run(job: tuple[str, int, int]) -> dict:
  kind, index, seed = job
  assert _STACK is not None
  return {"kind": kind, **run_real_scene(build(kind, index, seed), _STACK)}


def summarize(rows: list[dict]) -> dict:
  return {
    "n": len(rows),
    "lane_departures": sum(r["lane_departures"] for r in rows),
    "collisions": sum(r["collisions"] for r in rows),
    "harsh_brakes": sum(r["harsh_brakes"] for r in rows),
    "lat_dev_p95_m": round(float(np.percentile([r["lat_dev_max_m"] for r in rows], 95)), 3),
    "lat_accel_p95_mps2": round(float(np.percentile([r["lat_accel_max_mps2"] for r in rows], 95)), 2),
    "min_accel_mps2": min(r["min_accel_mps2"] for r in rows),
    "progress_mean": round(math.fsum(r["progress"] for r in rows) / len(rows), 3),
  }


def run(n_each: int, seed: int = 0, kinds: list[str] | None = None, workers: int | None = None) -> dict:
  jobs = [(kind, i, seed) for kind in (kinds or KINDS) for i in range(n_each)]
  with Pool(workers or os.cpu_count(), initializer=_init_worker) as pool:
    rows = pool.map(_run, jobs, chunksize=2)
  grouped = defaultdict(list)
  for row in rows:
    grouped[row["kind"]].append(row)
  return {"summary": {kind: summarize(group) for kind, group in grouped.items()}, "rows": rows}


def main() -> int:
  p = argparse.ArgumentParser()
  p.add_argument("--n-each", type=int, default=40)
  p.add_argument("--seed", type=int, default=0)
  p.add_argument("--kinds", nargs="*", choices=list(KINDS))
  p.add_argument("--workers", type=int)
  p.add_argument("--out", default="")
  args = p.parse_args()
  report = run(args.n_each, args.seed, args.kinds, args.workers)
  for kind, summary in report["summary"].items():
    print(kind, json.dumps(summary))
  if args.out:
    with open(args.out, "w") as f:
      json.dump(report, f, indent=2)
  return 0


if __name__ == "__main__":
  raise SystemExit(main())
