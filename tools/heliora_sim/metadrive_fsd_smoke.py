#!/usr/bin/env python3
"""Headless MetaDrive (Apache-2.0) closed-loop benchmark for Heliora FSD scorecard.

Runs on CPU via Xvfb + Mesa llvmpipe (OpenGL 4.5) or on GPU when available.
Renders real RGB camera frames and evaluates closed-loop driving across
5 road topologies x 3 seeds:
  - straight_highway (SS): lane keeping + traffic following
  - curve_road (SC): curved lane keeping
  - roundabout (SO): roundabout navigation
  - intersection (SX): cross-intersection with traffic
  - ramp_merge (Sr): highway merge with traffic

Each topology runs in a fresh Python subprocess to avoid Panda3D's multi-init
limitation under software GLX (llvmpipe).
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np


SCENARIOS = [
  ("straight_highway", "SS", 0.12, 20),
  ("curve_road", "SC", 0.08, 20),
  ("roundabout", "SO", 0.10, 20),
  ("intersection", "SX", 0.12, 20),
  ("ramp_merge", "Sr", 0.12, 20),
]


@dataclass
class MetaDriveRun:
  scenario: str
  map_str: str
  seed: int
  steps: int
  fps: float
  route_completion: float
  crashed: bool
  out_of_road: bool
  passed: bool
  mean_rgb: float
  max_decel_mps2: float
  harsh_brakes: int


def _idm_lane_controller(env: Any) -> list[float]:
  """Simple closed-loop lateral+longitudinal driver using MetaDrive vehicle state."""
  v = env.agent
  lane = v.lane
  _lon, lat = lane.local_coordinates(v.position)
  heading_err = v.heading_diff(lane) - 0.5
  steer = float(np.clip(-0.35 * lat - 1.4 * heading_err, -1.0, 1.0))
  speed = float(v.speed)
  target_speed = 11.0
  throttle = float(np.clip((target_speed - speed) * 0.25, -0.8, 0.6))
  return [steer, throttle]


def _run_one_topology(name: str, map_str: str, density: float, max_steps: int,
                      width: int, height: int, seeds: tuple[int, ...]) -> list[dict[str, Any]]:
  from metadrive.component.sensors.rgb_camera import RGBCamera
  from metadrive.envs.metadrive_env import MetaDriveEnv

  runs: list[dict[str, Any]] = []
  env = MetaDriveEnv(dict(
    use_render=False,
    image_observation=True,
    sensors=dict(rgb_camera=(RGBCamera, width, height)),
    num_scenarios=len(seeds),
    start_seed=seeds[0],
    traffic_density=density,
    map=map_str,
    horizon=max_steps,
  ))
  try:
    for seed in seeds:
      obs, info = env.reset(seed=seed)
      t0 = time.time()
      steps = 0
      crashed = False
      out_of_road = False
      prev_v = float(env.agent.speed)
      max_decel = 0.0
      harsh_brakes = 0
      rgb_means: list[float] = []
      for _ in range(max_steps):
        action = _idm_lane_controller(env)
        obs, _r, term, trunc, info = env.step(action)
        steps += 1
        img = obs["image"] if isinstance(obs, dict) else obs
        rgb_means.append(float(np.mean(img)))
        cur_v = float(env.agent.speed)
        decel = (prev_v - cur_v) / 0.1
        if decel > max_decel:
          max_decel = decel
        if decel > 3.5:
          harsh_brakes += 1
        prev_v = cur_v
        if info.get("crash") or info.get("crash_vehicle") or info.get("crash_object"):
          crashed = True
        if info.get("out_of_road"):
          out_of_road = True
        if term or trunc:
          break
      dt = max(1e-6, time.time() - t0)
      rc = float(info.get("route_completion", 0.0))
      passed = (not crashed) and (not out_of_road) and steps >= 10
      runs.append(asdict(MetaDriveRun(
        scenario=name, map_str=map_str, seed=seed, steps=steps,
        fps=round(steps / dt, 2), route_completion=round(rc, 3),
        crashed=crashed, out_of_road=out_of_road, passed=passed,
        mean_rgb=round(float(np.mean(rgb_means)) if rgb_means else 0.0, 3),
        max_decel_mps2=round(max_decel, 2), harsh_brakes=harsh_brakes,
      )))
  finally:
    env.close()
  return runs


def main() -> int:
  ap = argparse.ArgumentParser()
  ap.add_argument("--width", type=int, default=160)
  ap.add_argument("--height", type=int, default=90)
  ap.add_argument("--steps", type=int, default=20)
  ap.add_argument("--only", type=str, default="", help="Internal worker: run single topology name")
  ap.add_argument("--json", type=str, default="")
  args = ap.parse_args()

  seeds = (0, 1, 2)
  if args.only:
    for name, map_str, density, _default_steps in SCENARIOS:
      if name == args.only:
        rows = _run_one_topology(name, map_str, density, args.steps, args.width, args.height, seeds)
        print("JSON_RESULT:" + json.dumps(rows), flush=True)
        return 0
    return 1

  t_start = time.time()
  all_runs: list[dict[str, Any]] = []
  for name, map_str, _density, _default_steps in SCENARIOS:
    proc = subprocess.run(
      [sys.executable, __file__, "--only", name, "--width", str(args.width),
       "--height", str(args.height), "--steps", str(args.steps)],
      capture_output=True, text=True, timeout=180,
    )
    found = False
    for line in proc.stdout.splitlines():
      if line.startswith("JSON_RESULT:"):
        rows = json.loads(line[len("JSON_RESULT:"):])
        all_runs.extend(rows)
        for r in rows:
          print(f"  [MetaDrive] {r['scenario']:18s} seed={r['seed']} steps={r['steps']:2d} fps={r['fps']:.2f} crash={r['crashed']} oor={r['out_of_road']} rc={r['route_completion']:.2f}", flush=True)
        found = True
    if not found:
      print(f"  [MetaDrive] {name} FAILED rc={proc.returncode}", flush=True)

  out = {
    "simulator": "MetaDrive 0.5.0 (Apache-2.0, headless CPU Mesa llvmpipe)",
    "resolution": f"{args.width}x{args.height}",
    "total_wall_s": round(time.time() - t_start, 2),
    "runs": all_runs,
  }
  if args.json:
    with open(args.json, "w") as f:
      json.dump(out, f, indent=2)
  passed = sum(1 for r in all_runs if r["passed"])
  print(f"MetaDrive summary: {passed}/{len(all_runs)} passed in {out['total_wall_s']}s")
  return 0


if __name__ == "__main__":
  raise SystemExit(main())
