#!/usr/bin/env python3
"""Stop sign suite: the car's planner, LongControl and plant, with a simulated sign detector.

The detector model has the range, misses and size errors seen on recorded drives, 4 looks a second and 0.25 s of
delay. ``--off`` drives without sign input.

  python tools/heliora_sim/stop_sign_scenarios.py [--off] [--json out.json]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from multiprocessing import Pool
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
  sys.path.insert(0, str(REPO_ROOT))

from openpilot.selfdrive.heliora.stop_signs import SeenSign
from tools.heliora_sim.physics import DT_SIM, MODEL_Y_LENGTH_M, TeslaModelYPlant, TrafficActor, make_straight_road

KPH = 1.0 / 3.6
SEEDS = (1, 2, 3)
LOOK_EVERY = 5  # planner cycles, so 4 looks a second, which is what the comma's processor has time for
LATENCY_FRAMES = 5  # 0.25 s from exposure to planner
AT_M = 150.0
# How far away a sign is found, and the share of looks that miss it
LIGHT = {"day": (45.0, 0.2), "night": (35.0, 0.35)}


@dataclass
class SignScene:
  name: str
  kind: str  # "stop", "slow", "drive on" or "traffic"
  kph: float
  light: str = "day"
  right: float = 3.5
  width: float = 1.0  # of the sign, compared with 75 cm
  red: float = 0.5
  corners: float = 0.35
  aspect: float = 1.0
  noise: Callable[[np.random.Generator], list[SeenSign]] = lambda _rng: []
  real: bool = True
  sign: str = "stop"
  actors: Callable[[], list[TrafficActor]] = list
  duration_s: float = 40.0


def _queue() -> list[TrafficActor]:
  """A lead that stops at the line, waits for 5 s and goes."""
  def v(t: float, s: float) -> float:
    if s > AT_M + 3.0 or t > 22.0:
      return 40 * KPH
    return min(40 * KPH, float(np.sqrt(max(0.0, 3.0 * (AT_M - 6.0 - s)))))
  return [TrafficActor("lead", s=30.0, d=0.0, v=40 * KPH, v_fn=v)]


def build_scenes() -> list[SignScene]:
  scenes = [SignScene(f"stop_{light}_{kph}", "stop", kph, light) for light in LIGHT for kph in (20, 30, 40)]
  return scenes + [
    SignScene("stop_day_50", "stop", 50),
    SignScene("stop_small_40", "stop", 40, width=0.8),
    SignScene("stop_large_40", "stop", 40, width=1.2),
    SignScene("stop_left_side_40", "stop", 40, right=-4.0),
    SignScene("bus_same_way_40", "stop", 40, right=-1.5, sign="stopArm"),
    SignScene("bus_oncoming_30", "stop", 30, right=-5.0, sign="stopArm"),
    SignScene("bus_oncoming_40", "stop", 40, right=-5.0, sign="stopArm"),
    SignScene("bus_oncoming_50", "stop", 50, right=-5.0, sign="stopArm"),
    SignScene("give_way_40", "slow", 40, sign="giveWay"),
    SignScene("give_way_60", "slow", 60, sign="giveWay"),
    SignScene("on_other_road_40", "drive on", 40, right=9.5),
    SignScene("on_seen_from_side_40", "drive on", 40, aspect=0.5),
    SignScene("on_roadworks_60", "drive on", 60, corners=0.72),
    SignScene("on_speed_limit_60", "drive on", 60, red=0.02),
    SignScene("on_flicker_50", "drive on", 50, real=False, noise=lambda rng: [
      SeenSign(rng.uniform(8.0, 45.0), rng.uniform(-6.0, 6.0), 1.0, 0.6, 0.5, 0.35)] if rng.random() < 0.05 else []),  # recorded drives: 16 in 60 000 looks
    SignScene("on_highway_110", "drive on", 110),
    SignScene("traffic_queue_40", "traffic", 40, actors=_queue, duration_s=45.0),
    SignScene("traffic_panic_lead_40", "traffic", 40, actors=lambda: [TrafficActor(
      "lead", s=18.0 + MODEL_Y_LENGTH_M, d=0.0, v=40 * KPH, v_fn=lambda t, _s: float(np.interp(t, [0, 9, 10.6], [40 * KPH, 40 * KPH, 0])))]),
  ]


class SignCamera:
  def __init__(self, scene: SignScene, seed: int):
    self.scene, self.rng = scene, np.random.default_rng(seed + 733)
    self.frames: deque[list[SeenSign] | None] = deque([None] * LATENCY_FRAMES)

  def step(self, s: float, cycle: int) -> tuple[list[SeenSign] | None, float]:
    taken = None
    if cycle % LOOK_EVERY == 0:
      scene, rng = self.scene, self.rng
      reach, miss = LIGHT[scene.light]
      if scene.sign != "stop":  # a stop arm is small, and the detector was not made for give way signs
        reach, miss = {"stopArm": (28.0, miss), "giveWay": (35.0, 0.6)}[scene.sign]
      taken, ahead = scene.noise(rng), AT_M - s
      if scene.real and 5.0 < ahead < reach * scene.width and rng.random() > miss:
        size = rng.normal(1.0, 0.06) / scene.width
        taken.append(SeenSign(ahead * size, scene.right * size, scene.aspect * rng.normal(1.0, 0.06), float(rng.uniform(0.4, 0.9)),
                              scene.red + rng.normal(0.0, 0.05), scene.corners + rng.normal(0.0, 0.1), scene.sign))
    self.frames.append(taken)
    return self.frames.popleft(), LATENCY_FRAMES * 0.05


def run_scene(scene: SignScene, stack, seed: int = 1, enabled: bool = True) -> dict:
  v0 = scene.kph * KPH
  road = make_straight_road(3000.0)
  plant = TeslaModelYPlant(initial_v=v0)
  actors = scene.actors()
  stack.LoC.reset()
  stack.LoC.last_output_accel = 0.0
  stack.car_planner.reset(v0, "night" if scene.light == "night" else "clear", seed)
  planner = stack.car_planner.planner
  planner.update_uae_params()
  planner.update_uae_params = lambda: None
  planner.stop_signs_enabled = enabled
  camera = SignCamera(scene, seed)

  a_target, should_stop = 0.0, False
  speeds, accels, jerks = [], [], []
  min_gap, stopped_at = float("inf"), None
  for step in range(round(scene.duration_s / DT_SIM)):
    t, ego = step * DT_SIM, plant.state
    for act in actors:
      act.step(DT_SIM, t, ego.s)
      min_gap = min(min_gap, act.s - ego.s - (MODEL_Y_LENGTH_M + act.length_m) / 2.0)
    if step % 5 == 0:
      planner.seen_signs, planner.seen_signs_age = camera.step(ego.s, step // 5)
      a_free = float(np.clip(0.45 * (v0 - ego.v), -1.5, 1.5))
      a_target, should_stop = stack.car_planner.update(ego, actors, v0, a_free)
    CS = stack.car_structs.CarState.new_message(vEgo=float(ego.v), aEgo=float(ego.a), standstill=ego.v < 0.1)
    limits = stack.CI.get_pid_accel_limits(stack.CP, ego.v, v0)
    plant.step(0.0, float(stack.LoC.update(True, CS, a_target, should_stop, limits)), road)
    if ego.v > 0.05:
      speeds.append(ego.v)
      accels.append(ego.a)
      jerks.append(ego.long_jerk)
  if plant.state.v < 0.1:
    stopped_at = AT_M - plant.state.s
  return {
    "scenario": scene.name, "kind": scene.kind, "seed": seed,
    "stopped_before_sign_m": round(stopped_at, 1) if stopped_at is not None else None,
    "lost_kph": round(scene.kph - min(speeds) / KPH, 1),
    "hardest_mps2": round(min(accels), 2),
    "peak_jerk_mps3": round(float(np.max(np.abs(jerks))), 2),
    "min_gap_m": round(min_gap, 2) if actors else None,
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
  parser.add_argument("--off", action="store_true", help="drive without sign input, as before this feature")
  parser.add_argument("--json", default="")
  parser.add_argument("--workers", type=int, default=os.cpu_count() or 1)
  args = parser.parse_args()
  scenes = build_scenes()
  with Pool(args.workers) as pool:
    rows = pool.map(_job, [(i, seed, not args.off) for i in range(len(scenes)) for seed in SEEDS], chunksize=1)
  print(f"{'worst of ' + str(len(SEEDS)) + ' seeds':<24}{'stopped m before sign':>24}{'lost km/h':>11}{'hardest m/s2':>14}{'jerk m/s3':>11}{'gap m':>8}")
  for scene in scenes:
    runs = [r for r in rows if r["scenario"] == scene.name]
    stops = [r["stopped_before_sign_m"] for r in runs]
    where = "drove on" if None in stops else f"{min(stops):.1f} to {max(stops):.1f}"
    gap = f"{min(r['min_gap_m'] for r in runs):.1f}" if runs[0]["min_gap_m"] is not None else "-"
    print(f"{scene.name:<24}{where:>24}{max(r['lost_kph'] for r in runs):>11.1f}{min(r['hardest_mps2'] for r in runs):>14.2f}"
          f"{max(r['peak_jerk_mps3'] for r in runs):>11.2f}{gap:>8}")
  if args.json:
    Path(args.json).write_text(json.dumps(rows, indent=2))
  return 0


if __name__ == "__main__":
  raise SystemExit(main())
