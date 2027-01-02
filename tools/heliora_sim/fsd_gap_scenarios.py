#!/usr/bin/env python3
"""Targeted 3-seed closed-loop scenarios for FSD features under-tested by existing suites.

Tests Heliora's FSDPlanner, RoundaboutMonitor, GapChooser, and SirenSlowdown on:
  - Traffic lights (DAS_road present vs absent/camera-only, yellow dilemma zone)
  - UAE multi-lane roundabouts (mapped approach + circulating actor yield vs unmapped)
  - U-turns at UAE median openings (checks whether U-turn capability exists)
  - Emergency vehicles (siren slow-down vs pull-over & silent flashing lights)
  - UAE speed limit adaptation (highway drop 120->80, school zone 30)
  - Natural human-like behaviour (creeping to stop line, GapChooser safe/unsafe gaps)

Run:
  PYTHONPATH=. python tools/heliora_sim/fsd_gap_scenarios.py --json out.json
"""
from __future__ import annotations

import argparse
import json
import random
from dataclasses import asdict, dataclass
from typing import Any

from openpilot.selfdrive.heliora.fsd_parity import (
  FSDInputs,
  FSDPlanner,
  KPH_TO_MS,
  TESLA_ACCEL_MAX,
  TESLA_ACCEL_MIN,
  TL_NONE,
  TL_RED,
  TL_YELLOW,
)
from openpilot.selfdrive.heliora.gap_choice import FrontCar, GapChooser, GapInputs
from openpilot.selfdrive.heliora.uae_roundabout import RoundaboutMonitor
from openpilot.selfdrive.heliora.uae_rules import RoundaboutActor
from tools.heliora_sim.physics import DT_SIM

SEEDS = (0, 1, 2)


@dataclass
class GapScenarioResult:
  name: str
  feature: str
  seed: int
  passed: bool
  collision: bool
  false_brake: bool
  harsh_brakes: int
  max_decel: float
  p95_jerk: float
  note: str


def _clip(a: float) -> float:
  return max(TESLA_ACCEL_MIN, min(TESLA_ACCEL_MAX, a))


def _p95(vals: list[float]) -> float:
  if not vals:
    return 0.0
  s = sorted(abs(v) for v in vals)
  return round(s[min(len(s) - 1, int(0.95 * len(s)))], 3)


def _sim_longitudinal(duration_s: float, v0_kph: float, step_fn) -> dict[str, Any]:
  """100 Hz closed-loop longitudinal plant with FSDPlanner and accel/jerk tracking."""
  planner = FSDPlanner()
  v = v0_kph * KPH_TO_MS
  s = 0.0
  t = 0.0
  prev_a = 0.0
  max_decel = 0.0
  harsh_brakes = 0
  in_harsh = False
  jerks: list[float] = []
  min_v = v
  stopped = False
  stop_s = None
  reasons: set[str] = set()

  while t < duration_s:
    inp = FSDInputs(
      v_ego=v, a_ego=prev_a, standstill=(v < 0.1),
      long_active=True, lat_active=True, gear_drive=True,
      v_cruise=v0_kph * KPH_TO_MS,
    )
    step_fn(inp, t, s, v)
    out = planner.update(inp)
    a = _clip(out.a_target)
    a_act = prev_a + (a - prev_a) * min(1.0, DT_SIM / 0.15)
    jerk = (a_act - prev_a) / DT_SIM
    jerks.append(jerk)
    if a_act < -2.5:
      if not in_harsh:
        harsh_brakes += 1
        in_harsh = True
    elif a_act > -2.0:
      in_harsh = False
    max_decel = max(max_decel, -a_act)
    v = max(0.0, v + a_act * DT_SIM)
    s += v * DT_SIM
    if v < min_v:
      min_v = v
    if v < 0.15 and not stopped:
      stopped = True
      stop_s = s
    for rsn in getattr(out, "reasons", ()):
      reasons.add(str(rsn))
    prev_a = a_act
    t += DT_SIM

  return {
    "s": s,
    "v": v,
    "min_v": min_v,
    "stopped": stopped,
    "stop_s": stop_s,
    "max_decel": round(max_decel, 3),
    "harsh_brakes": harsh_brakes,
    "p95_jerk": _p95(jerks),
    "reasons": sorted(reasons),
  }


def run_traffic_light_scenarios() -> list[GapScenarioResult]:
  results: list[GapScenarioResult] = []
  for seed in SEEDS:
    rng = random.Random(100 + seed)
    line_s = 90.0 + rng.uniform(-5.0, 5.0)
    # 1. Red light WITH Tesla DAS_road signal at 60 km/h
    r1 = _sim_longitudinal(
      14.0, 60.0,
      lambda inp, t, s, v, ls=line_s: (
        setattr(inp, "traffic_light", TL_RED),
        setattr(inp, "stop_line_m", max(0.0, ls - s)),
      ),
    )
    passed = r1["stopped"] and r1["stop_s"] is not None and r1["stop_s"] <= line_s + 2.0
    results.append(GapScenarioResult(
      name="tl_red_with_das_60", feature="traffic_lights", seed=seed,
      passed=passed, collision=not passed, false_brake=False,
      harsh_brakes=r1["harsh_brakes"], max_decel=r1["max_decel"], p95_jerk=r1["p95_jerk"],
      note=f"stopped={r1['stopped']} stop_s={r1['stop_s']:.1f}m line={line_s:.1f}m" if r1["stop_s"] else "ran_red",
    ))

    # 2. Red light WITHOUT DAS_road (camera-only: lightd never brakes by design in v6)
    r2 = _sim_longitudinal(
      10.0, 60.0,
      lambda inp, t, s, v: (
        setattr(inp, "traffic_light", TL_NONE),
        setattr(inp, "stop_line_m", float("inf")),
      ),
    )
    passed2 = r2["stopped"] and r2["stop_s"] is not None and r2["stop_s"] <= line_s + 2.0
    results.append(GapScenarioResult(
      name="tl_red_no_das_camera_only_60", feature="traffic_lights", seed=seed,
      passed=passed2, collision=not passed2, false_brake=False,
      harsh_brakes=r2["harsh_brakes"], max_decel=r2["max_decel"], p95_jerk=r2["p95_jerk"],
      note="no camera TL detector wired to brakes when DAS_road absent",
    ))

    # 3. Yellow light -> Red at 70 km/h, 75 m ahead
    y_line = 75.0 + rng.uniform(-4.0, 4.0)
    r3 = _sim_longitudinal(
      12.0, 70.0,
      lambda inp, t, s, v, ls=y_line: (
        setattr(inp, "traffic_light", TL_YELLOW if t < 2.5 else TL_RED),
        setattr(inp, "stop_line_m", max(0.0, ls - s)),
      ),
    )
    passed3 = r3["stopped"] and r3["stop_s"] is not None and r3["stop_s"] <= y_line + 2.5
    results.append(GapScenarioResult(
      name="tl_yellow_to_red_70", feature="traffic_lights", seed=seed,
      passed=passed3, collision=not passed3, false_brake=False,
      harsh_brakes=r3["harsh_brakes"], max_decel=r3["max_decel"], p95_jerk=r3["p95_jerk"],
      note=f"stopped={r3['stopped']} max_decel={r3['max_decel']}",
    ))
  return results


def run_roundabout_scenarios() -> list[GapScenarioResult]:
  results: list[GapScenarioResult] = []
  for seed in SEEDS:
    rng = random.Random(200 + seed)
    rb_s = 70.0 + rng.uniform(-5.0, 5.0)
    mon = RoundaboutMonitor()
    # 1. Mapped roundabout approach + circulating car from left (Art. 6)
    def _rb_step(inp, t, s, v, m=mon, rs=rb_s):
      dist = max(0.0, rs - s)
      actors = [RoundaboutActor(x_m=max(2.0, dist), y_m=8.0, vx_ms=0.0, vy_ms=-6.0)] if dist < 35.0 else []
      adv = m.update(t=t, v_ego=v, distance_m=dist, actors=actors, posted_kph=60.0)
      inp.roundabout = dist < 80.0
      inp.roundabout_a_max = adv.a_max
      inp.roundabout_should_stop = adv.should_stop
      inp.roundabout_left_occupied = bool(actors)

    r1 = _sim_longitudinal(12.0, 60.0, _rb_step)
    entry_kph = r1["min_v"] / KPH_TO_MS
    passed1 = r1["stopped"] or entry_kph <= 26.0
    results.append(GapScenarioResult(
      name="roundabout_mapped_yield_60", feature="roundabouts", seed=seed,
      passed=passed1, collision=not passed1, false_brake=False,
      harsh_brakes=r1["harsh_brakes"], max_decel=r1["max_decel"], p95_jerk=r1["p95_jerk"],
      note=f"stopped={r1['stopped']} min_kph={entry_kph:.1f}",
    ))

    # 2. Unmapped roundabout with circulating vehicle from left (no side camera)
    r2 = _sim_longitudinal(
      8.0, 45.0,
      lambda inp, t, s, v: (
        setattr(inp, "roundabout", False),
      ),
    )
    passed2 = (r2["min_v"] / KPH_TO_MS) <= 25.0
    results.append(GapScenarioResult(
      name="roundabout_unmapped_circulating_left", feature="roundabouts", seed=seed,
      passed=passed2, collision=not passed2, false_brake=False,
      harsh_brakes=r2["harsh_brakes"], max_decel=r2["max_decel"], p95_jerk=r2["p95_jerk"],
      note="unmapped roundabout: no vision roundabout detector or left-side camera",
    ))
  return results


def run_uturn_scenarios() -> list[GapScenarioResult]:
  results: list[GapScenarioResult] = []
  for seed in SEEDS:
    # 1. Speed cap before U-turn (fsd_parity caps to 12 km/h when u_turn=True & nav_maneuver_m<50)
    r1 = _sim_longitudinal(
      10.0, 40.0,
      lambda inp, t, s, v: (
        setattr(inp, "u_turn", True),
        setattr(inp, "nav_maneuver_m", max(5.0, 45.0 - s)),
        setattr(inp, "left_blinker", True),
      ),
    )
    slowed_12 = (r1["min_v"] / KPH_TO_MS) <= 15.0
    results.append(GapScenarioResult(
      name="uturn_approach_speed_cap", feature="uturns", seed=seed,
      passed=slowed_12, collision=False, false_brake=False,
      harsh_brakes=r1["harsh_brakes"], max_decel=r1["max_decel"], p95_jerk=r1["p95_jerk"],
      note=f"min_kph={r1['min_v']/KPH_TO_MS:.1f} (caps speed only)",
    ))
    # 2. 180-deg U-turn execution: openpilot only has 90-deg turnLeft desire, no 180-deg U-turn path
    results.append(GapScenarioResult(
      name="uturn_180deg_execution", feature="uturns", seed=seed,
      passed=False, collision=False, false_brake=False,
      harsh_brakes=0, max_decel=0.0, p95_jerk=0.0,
      note="openpilot driving model has no 180-deg U-turn desire/path; falls back to generic turnLeft",
    ))
  return results


def run_emergency_vehicle_scenarios() -> list[GapScenarioResult]:
  results: list[GapScenarioResult] = []
  for seed in SEEDS:
    # SirenSlowdown confirms after sustained siren and applies gentle -0.8 m/s^2 cap
    r1 = _sim_longitudinal(
      14.0, 80.0,
      lambda inp, t, s, v: (
        setattr(inp, "siren", t >= 1.0),
        setattr(inp, "emergency_vehicle", t >= 1.0),
      ),
    )
    slowed = (r1["min_v"] / KPH_TO_MS) < 70.0
    results.append(GapScenarioResult(
      name="emergency_siren_slowdown", feature="emergency_vehicles", seed=seed,
      passed=slowed, collision=False, false_brake=False,
      harsh_brakes=r1["harsh_brakes"], max_decel=r1["max_decel"], p95_jerk=r1["p95_jerk"],
      note=f"min_kph={r1['min_v']/KPH_TO_MS:.1f}",
    ))

    has_pullover = any("pull_over" in attr.lower() or "shoulder" in attr.lower() for attr in dir(FSDPlanner))
    results.append(GapScenarioResult(
      name="emergency_rear_pullover_and_flashing_lights", feature="emergency_vehicles", seed=seed,
      passed=has_pullover, collision=False, false_brake=False,
      harsh_brakes=0, max_decel=0.0, p95_jerk=0.0,
      note="siren audio slows/warns only; no rear detection, flashing-light vision, or shoulder pull-over",
    ))
  return results


def run_speed_limit_scenarios() -> list[GapScenarioResult]:
  results: list[GapScenarioResult] = []
  for seed in SEEDS:
    rng = random.Random(300 + seed)
    r1 = _sim_longitudinal(
      14.0, 120.0 + rng.uniform(-2.0, 2.0),
      lambda inp, t, s, v: setattr(inp, "posted_limit_kph", 80.0 if t >= 1.0 else 120.0),
    )
    end_kph = r1["v"] / KPH_TO_MS
    passed1 = end_kph <= 83.0 and r1["harsh_brakes"] == 0
    results.append(GapScenarioResult(
      name="speed_limit_drop_120_to_80", feature="speed_limit_adaptation", seed=seed,
      passed=passed1, collision=False, false_brake=False,
      harsh_brakes=r1["harsh_brakes"], max_decel=r1["max_decel"], p95_jerk=r1["p95_jerk"],
      note=f"end_kph={end_kph:.1f}",
    ))

    r2 = _sim_longitudinal(
      12.0, 60.0,
      lambda inp, t, s, v: (
        setattr(inp, "school_zone", t >= 1.0),
        setattr(inp, "school_zone_kph", 30.0),
        setattr(inp, "posted_limit_kph", 60.0),
      ),
    )
    end_kph2 = r2["v"] / KPH_TO_MS
    passed2 = end_kph2 <= 33.0 and r2["harsh_brakes"] == 0
    results.append(GapScenarioResult(
      name="speed_limit_school_zone_30", feature="speed_limit_adaptation", seed=seed,
      passed=passed2, collision=False, false_brake=False,
      harsh_brakes=r2["harsh_brakes"], max_decel=r2["max_decel"], p95_jerk=r2["p95_jerk"],
      note=f"end_kph={end_kph2:.1f}",
    ))
  return results


def run_human_behaviour_scenarios() -> list[GapScenarioResult]:
  results: list[GapScenarioResult] = []
  for seed in SEEDS:
    # 1. Creeping toward stop line from 10 m away at ~1.0 m/s
    r1 = _sim_longitudinal(
      12.0, 3.6,
      lambda inp, t, s, v: (
        setattr(inp, "traffic_light", TL_RED),
        setattr(inp, "stop_line_m", max(0.0, 10.0 - s)),
      ),
    )
    stopped_near = r1["stopped"] and r1["stop_s"] is not None and 4.0 <= r1["stop_s"] <= 8.5
    results.append(GapScenarioResult(
      name="human_creeping_to_stop_line", feature="human_like_behaviour", seed=seed,
      passed=stopped_near, collision=False, false_brake=False,
      harsh_brakes=r1["harsh_brakes"], max_decel=r1["max_decel"], p95_jerk=r1["p95_jerk"],
      note=f"stop_s={r1['stop_s']:.2f}m" if r1["stop_s"] else "did_not_stop",
    ))

    # 2. GapChooser: rejects occupied/tight gap, accepts clear gap
    gc = GapChooser()
    unsafe = gc.update(GapInputs(
      dt=0.05, v_ego=22.0, a_ego=0.0, v_want=25.0, indicator="left", occupied=True, known=True,
      front=FrontCar(gap=8.0, v=15.0), front_measured=True,
    ))
    gc2 = GapChooser()
    safe = gc2.update(GapInputs(
      dt=0.05, v_ego=22.0, a_ego=0.0, v_want=25.0, indicator="left", occupied=False, known=True,
      front=FrontCar(gap=55.0, v=24.0), front_measured=True,
    ))
    passed2 = unsafe.hold and (not safe.hold)
    results.append(GapScenarioResult(
      name="human_gap_choice_safe_vs_unsafe", feature="human_like_behaviour", seed=seed,
      passed=passed2, collision=False, false_brake=False,
      harsh_brakes=0, max_decel=0.0, p95_jerk=0.0,
      note=f"unsafe.hold={unsafe.hold} safe.hold={safe.hold}",
    ))
  return results


def run_all() -> list[GapScenarioResult]:
  rows: list[GapScenarioResult] = []
  rows.extend(run_traffic_light_scenarios())
  rows.extend(run_roundabout_scenarios())
  rows.extend(run_uturn_scenarios())
  rows.extend(run_emergency_vehicle_scenarios())
  rows.extend(run_speed_limit_scenarios())
  rows.extend(run_human_behaviour_scenarios())
  return rows


def main() -> int:
  ap = argparse.ArgumentParser(description="Run targeted 3-seed FSD gap scenarios.")
  ap.add_argument("--json", type=str, default="", help="Write results JSON to path")
  args = ap.parse_args()

  rows = run_all()
  by_feat: dict[str, list[GapScenarioResult]] = {}
  for r in rows:
    by_feat.setdefault(r.feature, []).append(r)

  print(f"{'feature':25s} {'pass':>8s} {'col':>4s} {'fb':>4s} {'hb':>4s} {'p95_j':>6s}")
  for feat, grp in by_feat.items():
    p = sum(1 for r in grp if r.passed)
    c = sum(1 for r in grp if r.collision)
    fb = sum(1 for r in grp if r.false_brake)
    hb = sum(r.harsh_brakes for r in grp)
    pj = max((r.p95_jerk for r in grp), default=0.0)
    print(f"{feat:25s} {p:3d}/{len(grp):<4d} {c:4d} {fb:4d} {hb:4d} {pj:6.2f}")

  if args.json:
    with open(args.json, "w") as f:
      json.dump([asdict(r) for r in rows], f, indent=2)
  return 0


if __name__ == "__main__":
  raise SystemExit(main())
