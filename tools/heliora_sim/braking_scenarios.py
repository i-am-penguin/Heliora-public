#!/usr/bin/env python3
"""Braking smoothness suite: the car's planner, LongControl and plant behind simulated traffic.

Every scene brakes with the code the car runs (see ``car_planner.py``). Scenes
are seeded and repeatable. This never reads the sealed holdout or user drives.

  python tools/heliora_sim/braking_scenarios.py [--json out.json] [--workers 4] [--long-safety]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from collections.abc import Callable
from dataclasses import dataclass
from multiprocessing import Pool
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if sys.path[0] != str(REPO_ROOT):
  sys.path.insert(0, str(REPO_ROOT))  # ahead of tools/, which has a scripts package too

from scripts.holdout_metrics import emergency_from_lead, is_harsh_brake
from tools.heliora_sim.physics import DT_SIM, MODEL_Y_LENGTH_M, TeslaModelYPlant, TrafficActor, make_straight_road

KPH = 1.0 / 3.6
LANE_M = 3.65
FOLLOW_S = 1.45
STOP_GAP_M = 6.0
SEEDS = (1, 2, 3)


@dataclass
class BrakingScene:
  name: str
  kind: str
  v0: float
  actors: Callable[[], list[TrafficActor]]
  duration_s: float = 20.0
  weather: str = "clear"


def _profile(points: list[tuple[float, float]]) -> Callable[[float, float], float]:
  ts, vs = zip(*points, strict=True)
  return lambda t, _s: float(np.interp(t, ts, vs))


def _car(name: str, gap_m: float, points: list[tuple[float, float]], d: float = 0.0, d_fn=None) -> TrafficActor:
  return TrafficActor(name, s=gap_m + MODEL_Y_LENGTH_M / 2.0 + 2.3, d=d, v=points[0][1], v_fn=_profile(points), d_fn=d_fn)


def _slide(d0: float, d1: float, start_s: float, dur_s: float) -> Callable[[float, float], float]:
  def d_fn(t: float, _s: float) -> float:
    u = float(np.clip((t - start_s) / dur_s, 0.0, 1.0))
    return d0 + (d1 - d0) * u * u * (3.0 - 2.0 * u)
  return d_fn


def build_scenes() -> list[BrakingScene]:
  out: list[BrakingScene] = []

  def add(kind: str, label: str, v0: float, actors, **kw) -> None:
    out.append(BrakingScene(f"{kind}_{label}", kind, v0, actors, **kw))

  for kph in (50, 80, 120):
    v = kph * KPH
    gap = STOP_GAP_M + FOLLOW_S * v
    # The lead slows to 40% of its speed, holds, then pulls away.
    for decel in (1.0, 2.0, 3.0):
      t_end = 3.0 + 0.6 * v / decel
      add("slowing_lead", f"{kph}_{decel:.0f}", v, lambda v=v, gap=gap, t_end=t_end: [
        _car("lead", gap, [(0, v), (3, v), (t_end, 0.4 * v), (t_end + 4, 0.4 * v), (t_end + 10, v)])], duration_s=t_end + 10)
    # Emergency stops. At 4.5 m/s^2 full braking just avoids the lead. At 7 m/s^2 it cannot,
    # because we are capped at 3.48 m/s^2, so only the impact speed counts there.
    for kind, decel in (("panic_lead", 4.5), ("unavoidable", 7.0)):
      add(kind, f"{kph}", v, lambda v=v, gap=gap, decel=decel: [
        _car("lead", gap, [(0, v), (3, v), (3 + v / decel, 0.0)])], duration_s=16)
    # A car from the next lane moves in ahead, slower than us.
    for slower, headway in ((1.0, 0.8), (4.0, 1.0), (8.0, 1.4)):
      add("cut_in", f"{kph}_{slower:.0f}", v, lambda v=v, slower=slower, headway=headway: [
        _car("cutter", 3.0 + headway * v + 2.0 * slower, [(0, v - slower)], d=LANE_M, d_fn=_slide(LANE_M, 0.0, 2.0, 2.5))], duration_s=15)
    add("steady_follow", f"{kph}", v, lambda v=v, gap=gap: [_car("lead", gap, [(0, v)])], duration_s=15)

  for peak in (4.0, 8.0):
    waves = [(0.0, peak)] + [(t, 0.6 if i % 2 == 0 else peak) for i, t in enumerate(np.arange(5.0, 40.0, 5.0))]
    add("stop_and_go", f"{peak:.0f}", peak, lambda peak=peak, waves=waves: [_car("lead", STOP_GAP_M + FOLLOW_S * peak, waves)], duration_s=38)
  add("stop_and_go", "full_stop", 6.0, lambda: [_car("lead", 14.0, [(0, 6), (3, 6), (6, 0), (12, 0), (16, 6), (21, 6), (24, 0)])], duration_s=30)

  for kph, gap in ((60, 100.0), (80, 105.0), (90, 108.0)):
    add("stopped_queue", f"{kph}", kph * KPH, lambda gap=gap: [
      _car("queue0", gap, [(0, 0.0)]), _car("queue1", gap + 8.0, [(0, 0.0)])], duration_s=18)

  # Highway traffic that stops. The lead's lead brakes a second before the lead.
  for kph in (120, 130, 140):
    v = kph * KPH
    gap = STOP_GAP_M + FOLLOW_S * v
    for label, decel, v_end in (("stops", 3.0, 0.0), ("crawls", 2.0, 20 * KPH)):
      t_brake = (v - v_end) / decel
      add("congestion", f"{label}_{kph}", v, lambda v=v, gap=gap, v_end=v_end, t_brake=t_brake: [
        _car("lead", gap, [(0, v), (3, v), (3 + t_brake, v_end)]),
        _car("leads_lead", 2 * gap, [(0, v), (2, v), (2 + t_brake, v_end)])], duration_s=t_brake + 12)
    # The lead brakes for 4 s, then swerves and shows a stopped queue 70 m ahead of it.
    add("congestion", f"reveal_{kph}", v, lambda v=v, gap=gap: [
      _car("lead", gap, [(0, v), (3, v), (7, v - 8), (12, v - 8)], d_fn=_slide(0.0, LANE_M, 6.5, 1.5)),
      _car("queue", gap + 7.5 * v - 20 + 70, [(0, 0.0)])], duration_s=20)
    add("congestion", f"queue_{kph}", v, lambda: [_car("queue0", 160.0, [(0, 0.0)]), _car("queue1", 168.0, [(0, 0.0)])], duration_s=14)
    add("congestion", f"slow_queue_{kph}", v, lambda: [_car("queue0", 160.0, [(0, 30 * KPH)]), _car("queue1", 175.0, [(0, 30 * KPH)])], duration_s=20)

  add("night", "slowing_lead", 25.0, lambda: [_car("lead", 42.0, [(0, 25), (3, 25), (8, 10), (12, 10), (18, 20)])], weather="night")
  add("night", "cut_in", 25.0, lambda: [_car("cutter", 26.0, [(0, 20)], d=LANE_M, d_fn=_slide(LANE_M, 0.0, 2.0, 2.5))], weather="night")
  return out


def run_scene(scene: BrakingScene, stack, seed: int = 1) -> dict:
  road = make_straight_road(3000.0)
  plant = TeslaModelYPlant(initial_v=scene.v0)
  actors = scene.actors()
  stack.LoC.reset()
  stack.LoC.last_output_accel = 0.0
  stack.car_planner.reset(scene.v0, scene.weather, seed)

  a_target, should_stop, was_harsh, braking = 0.0, False, False, False
  harsh = pulses = rolls = 0
  held = False
  last_release = -99.0
  min_gap = float("inf")
  impact = 0.0
  accels, jerks = [], []
  for step in range(int(round(scene.duration_s / DT_SIM))):
    t = step * DT_SIM
    ego = plant.state
    for act in actors:
      act.step(DT_SIM, t, ego.s)
    if step % 5 == 0:
      a_free = float(np.clip(0.45 * (scene.v0 - ego.v), -1.5, 1.5))
      a_target, should_stop = stack.car_planner.update(ego, actors, scene.v0, a_free)

    CS = stack.car_structs.CarState.new_message(vEgo=float(ego.v), aEgo=float(ego.a), standstill=ego.v < 0.1)
    limits = stack.CI.get_pid_accel_limits(stack.CP, ego.v, scene.v0)
    plant.step(0.0, float(stack.LoC.update(True, CS, a_target, should_stop, limits)), road)

    emergency = False
    for act in actors:
      if abs(act.d - ego.d) < 1.8 and act.s > ego.s:
        gap = act.s - ego.s - (MODEL_Y_LENGTH_M + act.length_m) / 2.0
        closing = ego.v - act.v
        min_gap = min(min_gap, gap)
        emergency |= emergency_from_lead(gap_m=gap, closing_mps=closing, in_path=True)
        if gap <= 0.0:
          impact = max(impact, closing)
    now_harsh = is_harsh_brake(t=t, v_mps=ego.v, accel=ego.a, long_jerk=ego.long_jerk, emergency=emergency)
    harsh += now_harsh and not was_harsh
    was_harsh = now_harsh
    # A pulse is braking again within 3 s of letting go.
    if braking and ego.a > -0.2:
      braking, last_release = False, t
    elif not braking and ego.a < -0.6:
      braking = True
      pulses += t - last_release < 3.0
    # Brakes let go at a standstill and then needed again.
    if ego.v < 0.05:
      if held and not should_stop:
        rolls += 1
      held = should_stop
    # The plant keeps reporting brake force after the car stops. Nobody feels that.
    if ego.v > 0.05:
      accels.append(ego.a)
      jerks.append(ego.long_jerk)
    if min_gap <= 0.0:
      break

  return {
    "scenario": scene.name, "kind": scene.kind, "seed": seed,
    "collisions": int(min_gap <= 0.0), "impact_mps": round(impact, 2), "min_gap_m": round(min_gap, 2),
    "harsh_brakes": harsh, "brake_pulses": pulses,
    "standstill_releases": max(0, rolls - 1) if scene.kind == "stop_and_go" else rolls,
    "min_accel_mps2": round(min(accels), 2),
    "peak_brake_jerk_mps3": round(-min(jerks), 2),
    "peak_jerk_mps3": round(float(np.max(np.abs(jerks))), 2),
  }


def summarize(rows: list[dict]) -> dict:
  return {
    "n": len(rows),
    "collisions": sum(r["collisions"] for r in rows),
    "harsh_brakes": sum(r["harsh_brakes"] for r in rows),
    "brake_pulses": sum(r["brake_pulses"] for r in rows),
    "standstill_releases": sum(r["standstill_releases"] for r in rows),
    "p95_peak_jerk_mps3": round(float(np.percentile([r["peak_jerk_mps3"] for r in rows], 95)), 2),
    "mean_peak_decel_mps2": round(float(np.mean([r["min_accel_mps2"] for r in rows])), 2),
    "min_gap_m": min(r["min_gap_m"] for r in rows),
    "max_impact_mps": max(r["impact_mps"] for r in rows),
  }


_stack = None


def _job(job: tuple[int, int, bool]) -> dict:
  global _stack
  index, seed, long_safety = job
  if _stack is None:
    from tools.heliora_sim.branch_hooks import load_branch_stack
    from tools.heliora_sim.car_planner import use_car_planner
    _stack = load_branch_stack()
    use_car_planner(_stack, long_safety=long_safety)
  return run_scene(build_scenes()[index], _stack, seed)


def run_suite(workers: int = 1, long_safety: bool = False) -> dict:
  jobs = [(i, seed, long_safety) for i in range(len(build_scenes())) for seed in SEEDS]
  if workers > 1:
    with Pool(workers) as pool:
      rows = pool.map(_job, jobs, chunksize=2)
  else:
    rows = [_job(j) for j in jobs]
  kinds = dict.fromkeys(r["kind"] for r in rows)
  return {"summary": summarize(rows), "by_kind": {k: summarize([r for r in rows if r["kind"] == k]) for k in kinds}, "results": rows}


def main() -> int:
  parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  parser.add_argument("--json", default="")
  parser.add_argument("--workers", type=int, default=os.cpu_count() or 1)
  parser.add_argument("--long-safety", action="store_true", help="turn the HelioraLongitudinalSafety option on")
  args = parser.parse_args()
  report = run_suite(args.workers, args.long_safety)
  print(f"{'kind':<16}" + "".join(f"{k:>21}" for k in report["summary"]))
  for name, row in {**report["by_kind"], "ALL": report["summary"]}.items():
    print(f"{name:<16}" + "".join(f"{v:>21}" for v in row.values()))
  if args.json:
    Path(args.json).write_text(json.dumps(report, indent=2))
  return 0


if __name__ == "__main__":
  raise SystemExit(main())
