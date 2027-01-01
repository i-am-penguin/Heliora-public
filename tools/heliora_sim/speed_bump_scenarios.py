#!/usr/bin/env python3
"""Speed bump suite: the car's planner, LongControl and plant, with a simulated bump camera.

The camera model measures distance from pixels like ``speed_bump_vision.locate``, with a nodding
car, missed frames, limited range in low light, latency, and several kinds of false detections.
It is not evidence about how well a trained model sees. ``--off`` drives without bump input.

  python tools/heliora_sim/speed_bump_scenarios.py [--off] [--json out.json]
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

from openpilot.selfdrive.heliora.speed_bump_vision import CAMERA_HZ, FRAMES_PER_RUN, REFERENCE_FOCAL_PX, SeenBump
from tools.heliora_sim.physics import DT_SIM, MODEL_Y_LENGTH_M, TeslaModelYPlant, TrafficActor, make_straight_road

KPH = 1.0 / 3.6
SEEDS = (1, 2, 3)
CAMERA_HEIGHT_M = 1.22
FRAME_S = FRAMES_PER_RUN / CAMERA_HZ
LATENCY_FRAMES = 5  # planner cycles, 0.25 s from exposure to planner
# Assumed, not measured: how far away a bump is found, and the share of frames that miss it. Only "painted" has paint.
LIGHT = {"painted": (55.0, 0.10), "day": (38.0, 0.15), "dusk": (30.0, 0.30), "night": (22.0, 0.45)}


@dataclass
class BumpScene:
  name: str
  kind: str  # "bump", "false" or "traffic"
  kph: float
  light: str = "day"
  bumps: tuple[float, ...] = ()  # real bumps, meters from the start
  false: Callable[[float, float, np.random.Generator], list[float]] | None = None  # (t, s, rng) -> distances
  actors: Callable[[], list[TrafficActor]] = list
  duration_s: float = 25.0


def _shadow(at: float, gone_at: float) -> Callable[[float, float, np.random.Generator], list[float]]:
  """Looks like a bump from afar and stops looking like one when ``gone_at`` meters are left."""
  return lambda _t, s, _rng: [at - s] if gone_at < at - s < 38.0 else []


def build_scenes() -> list[BumpScene]:
  scenes = [BumpScene(f"bump_{light}_{kph}", "bump", kph, light, (150.0,)) for light in LIGHT for kph in (30, 40, 50, 60)]
  scenes += [
    BumpScene("bump_pair_40", "bump", 40, "day", (150.0, 190.0), duration_s=35.0),
    BumpScene("false_flicker_50", "false", 50, false=lambda _t, _s, rng: [rng.uniform(8.0, 35.0)] if rng.random() < 0.3 else []),
    BumpScene("false_reflection_50", "false", 50, false=lambda _t, _s, _rng: [18.0]),
    BumpScene("false_frozen_50", "false", 50, false=lambda t, _s, _rng: [25.0] if t > 5.0 else []),
    BumpScene("false_shadow_far_50", "false", 50, false=_shadow(150.0, 25.0)),
    BumpScene("false_shadow_near_50", "false", 50, false=_shadow(150.0, 12.0)),
    BumpScene("false_convincing_50", "false", 50, false=_shadow(150.0, 0.0)),
    BumpScene("false_repeating_50", "false", 50, duration_s=40.0,
              false=lambda _t, s, _rng: [60.0 - s % 60.0] if 12.0 < 60.0 - s % 60.0 < 38.0 else []),
    BumpScene("false_highway_100", "false", 100, false=_shadow(300.0, 0.0)),
    BumpScene("false_highway_120", "false", 120, false=_shadow(300.0, 0.0)),
    # A lead that brakes hard while the car is slowing for a bump: the lead must still win.
    BumpScene("traffic_panic_lead_50", "traffic", 50, "day", (150.0,), duration_s=20.0, actors=lambda: [TrafficActor(
      "lead", s=26.0 + MODEL_Y_LENGTH_M, d=0.0, v=50 * KPH, v_fn=lambda t, _s: float(np.interp(t, [0, 8, 11.1], [50 * KPH, 50 * KPH, 0])))]),
  ]
  return scenes


class BumpCamera:
  def __init__(self, scene: BumpScene, seed: int):
    self.scene, self.rng = scene, np.random.default_rng(seed + 4021)
    self.nod = 0.0
    self.frames: deque[list[SeenBump] | None] = deque([None] * LATENCY_FRAMES)

  def _measure(self, distance: float) -> SeenBump | None:
    pixels = REFERENCE_FOCAL_PX * (CAMERA_HEIGHT_M / distance + self.nod) + self.rng.normal(0.0, 1.0)
    if pixels <= 20.0:
      return None
    return SeenBump(REFERENCE_FOCAL_PX * CAMERA_HEIGHT_M / pixels, -2.0, 2.0, float(self.rng.uniform(0.5, 0.95)))

  def step(self, t: float, s: float, cycle: int) -> tuple[list[SeenBump] | None, float]:
    """One planner cycle. Returns the camera result that reaches the planner now, and its age."""
    self.nod += 0.1 * (0.0 - self.nod) + self.rng.normal(0.0, np.radians(0.05))
    taken = None
    if cycle % round(FRAME_S / 0.05) == 0:
      reach, miss = LIGHT[self.scene.light]
      distances = [b - s for b in self.scene.bumps if 4.0 < b - s < reach and self.rng.random() > miss]
      if self.scene.false is not None:
        distances += [d for d in self.scene.false(t, s, self.rng) if d > 4.0]
      taken = [seen for d in distances if (seen := self._measure(d)) is not None]
    self.frames.append(taken)
    return self.frames.popleft(), LATENCY_FRAMES * 0.05


def run_scene(scene: BumpScene, stack, seed: int = 1, enabled: bool = True) -> dict:
  v0 = scene.kph * KPH
  road = make_straight_road(3000.0)
  plant = TeslaModelYPlant(initial_v=v0)
  actors = scene.actors()
  stack.LoC.reset()
  stack.LoC.last_output_accel = 0.0
  stack.car_planner.reset(v0, "night" if scene.light == "night" else "clear", seed)
  planner = stack.car_planner.planner
  camera = BumpCamera(scene, seed)

  a_target, should_stop = 0.0, False
  crossing: dict[float, float] = {}
  speeds, accels, jerks = [], [], []
  min_gap = float("inf")
  for step in range(round(scene.duration_s / DT_SIM)):
    t, ego = step * DT_SIM, plant.state
    for act in actors:
      act.step(DT_SIM, t, ego.s)
      min_gap = min(min_gap, act.s - ego.s - (MODEL_Y_LENGTH_M + act.length_m) / 2.0)
    if step % 5 == 0:
      seen, age = camera.step(t, ego.s, step // 5)
      planner.seen_bumps, planner.seen_bumps_age = (seen, age) if enabled else (None, 0.0)
      a_free = float(np.clip(0.45 * (v0 - ego.v), -1.5, 1.5))
      a_target, should_stop = stack.car_planner.update(ego, actors, v0, a_free)
    CS = stack.car_structs.CarState.new_message(vEgo=float(ego.v), aEgo=float(ego.a), standstill=ego.v < 0.1)
    limits = stack.CI.get_pid_accel_limits(stack.CP, ego.v, v0)
    plant.step(0.0, float(stack.LoC.update(True, CS, a_target, should_stop, limits)), road)
    for bump in scene.bumps:
      if ego.s >= bump and bump not in crossing:
        crossing[bump] = ego.v
    if ego.v > 0.05:
      speeds.append(ego.v)
      accels.append(ego.a)
      jerks.append(ego.long_jerk)
  return {
    "scenario": scene.name, "kind": scene.kind, "seed": seed,
    "bump_kph": round(max(crossing.values()) / KPH, 1) if crossing else None,
    "lost_kph": round(scene.kph - min(speeds) / KPH, 1),
    "end_kph": round(speeds[-1] / KPH, 1),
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
  parser.add_argument("--off", action="store_true", help="drive without bump input, as before this feature")
  parser.add_argument("--json", default="")
  parser.add_argument("--workers", type=int, default=os.cpu_count() or 1)
  args = parser.parse_args()
  scenes = build_scenes()
  with Pool(args.workers) as pool:
    rows = pool.map(_job, [(i, seed, not args.off) for i in range(len(scenes)) for seed in SEEDS])
  print(f"{'worst of ' + str(len(SEEDS)) + ' seeds':<24}{'at bump km/h':>13}{'mean':>7}{'lost km/h':>11}{'hardest m/s2':>14}{'jerk m/s3':>11}{'gap m':>8}")
  for scene in scenes:
    runs = [r for r in rows if r["scenario"] == scene.name]
    bump = f"{max(r['bump_kph'] for r in runs):.1f}" if scene.bumps else "-"
    mean = f"{np.mean([r['bump_kph'] for r in runs]):.1f}" if scene.bumps else "-"
    gap = f"{min(r['min_gap_m'] for r in runs):.1f}" if runs[0]["min_gap_m"] is not None else "-"
    print(f"{scene.name:<24}{bump:>13}{mean:>7}{max(r['lost_kph'] for r in runs):>11.1f}{min(r['hardest_mps2'] for r in runs):>14.2f}"
          f"{max(r['peak_jerk_mps3'] for r in runs):>11.2f}{gap:>8}")
  if args.json:
    Path(args.json).write_text(json.dumps(rows, indent=2))
  return 0


if __name__ == "__main__":
  raise SystemExit(main())
