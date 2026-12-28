"""
Closed-loop route lane-change scenarios: FSDPlanner + the real DesireHelper + a lane-level road and a driver model.

Everything here is generated from the parameters below. It reads no recorded drives and never touches
the sealed holdout. Run: PYTHONPATH=. python -m tools.heliora_sim.nav_lane_scenarios
"""
from __future__ import annotations

import random
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from types import SimpleNamespace

from openpilot.cereal import log
from openpilot.common.realtime import DT_MDL
from openpilot.selfdrive.controls.lib.desire_helper import DesireHelper
from openpilot.selfdrive.heliora.fsd_parity import FSDInputs, FSDPlanner, desire_to_nav
from openpilot.selfdrive.heliora.nav_lane_change import APPROACH_DECEL_MAX, Lane, commit_distance_m

KPH = 1.0 / 3.6
CROSS_S = 4.0  # time for the model to move over one lane

NEVER = float("inf")


@dataclass
class NavScenario:
  name: str
  maneuver: str
  modifier: str
  v_kph: float = 120.0
  start_m: float = 2500.0
  lanes: int = 4
  start_lane: int = 1        # 0 = leftmost
  driver_delay_s: float = 1.5  # from request to stalk, NEVER = forgets the indicator
  driver_signals_final: bool = True
  occupied: tuple[tuple[float, float], ...] = ()  # (from_m, to_m) before the maneuver: target side occupied
  no_change: tuple[tuple[float, float], ...] = ()
  guidance: tuple[bool, ...] = ()
  slow_lead: bool = False
  steer_without_indicator: bool = False
  expect_lanes: tuple[int, ...] = ()   # acceptable final lanes
  expect_missed: bool = False


@dataclass
class NavResult:
  final_lane: int = 0
  changes: int = 0
  missed: bool = False
  chimes: int = 0
  min_accel: float = 0.0
  desires: set[str] = field(default_factory=set)
  violations: list[str] = field(default_factory=list)


def run(sc: NavScenario) -> NavResult:
  planner, helper = FSDPlanner(), DesireHelper()
  res = NavResult()
  v = sc.v_kph * KPH
  dist, t, lane = sc.start_m, 0.0, sc.start_lane
  asked_since: float | None = None
  asked_side = "none"
  indicator, indicator_off_at = "none", 0.0
  progress, crossing = 0.0, "none"
  starting = log.LaneChangeState.laneChangeStarting
  final_side = "left" if "left" in sc.modifier or "uturn" in sc.modifier else "right"

  while dist > 0.0:
    side_blocked = any(b <= dist <= a for a, b in sc.occupied)
    zone = any(b <= dist <= a for a, b in sc.no_change)
    out = planner.update(FSDInputs(
      t_s=t, v_ego=v, long_active=True, lat_active=True, posted_limit_kph=sc.v_kph,
      nav_desire=desire_to_nav(sc.maneuver, sc.modifier), nav_maneuver_type=sc.maneuver, nav_modifier=sc.modifier, nav_maneuver_m=dist,
      nav_lanes=tuple(Lane(a) for a in sc.guidance),
      lane_to_left=lane > 0, lane_to_right=lane < sc.lanes - 1,
      left_blindspot=side_blocked, right_blindspot=side_blocked, no_lane_change_zone=zone,
      left_blinker=indicator == "left", right_blinker=indicator == "right",
      lane_change_active=helper.lane_change_state == starting,
      driver_steer=final_side if sc.steer_without_indicator else "none",
      slower_lead=sc.slow_lead, lead_present=sc.slow_lead, lead_d_rel=80.0, lead_v=v - 4.0,
    ))
    res.chimes += out.lane_change_chime
    res.missed = res.missed or out.nav_phase == "missed"
    res.min_accel = min(res.min_accel, out.a_target if out.a_target < 1e3 else 0.0)
    if out.desire != "none":
      res.desires.add(out.desire)

    if out.desire in ("turnLeft", "turnRight", "keepLeft", "keepRight") and indicator != final_side:
      res.violations.append("route desire without indicator")

    # Driver: answers a request after a delay, then cancels once across. Also signals the maneuver itself.
    want = out.proposed_lane_change
    if want == "none" and out.advisory.endswith("indicator") and sc.driver_signals_final:
      want = final_side
    if want != asked_side:
      asked_side, asked_since = want, t if want != "none" else None
    if indicator == "none" and asked_since is not None and t - asked_since >= sc.driver_delay_s:
      indicator, indicator_off_at = asked_side, t + (CROSS_S + 1.0 if dist > commit_distance_m(v) else NEVER)
    elif indicator != "none" and t > indicator_off_at:
      indicator, asked_side, asked_since = "none", "none", None

    was = helper.lane_change_state
    cs = SimpleNamespace(vEgo=v, leftBlinker=indicator == "left", rightBlinker=indicator == "right", steeringPressed=False,
                         steeringTorque=0.0, leftBlindspot=side_blocked, rightBlindspot=side_blocked)
    lc_prob = 0.0 if crossing == "none" else 1.0 - progress / CROSS_S
    helper.update(cs, True, lc_prob, auto_lane_change_dir=out.proposed_lane_change, nav_desire=out.desire)

    # Plant
    if helper.lane_change_state == starting and was != starting:
      crossing = "left" if helper.lane_change_direction == log.LaneChangeDirection.left else "right"
      progress = 0.0
      if indicator != crossing:
        res.violations.append(f"crossing {crossing} without indicator at {dist:.0f} m")
      if dist < commit_distance_m(v):
        res.violations.append(f"late change at {dist:.0f} m")
      if zone or side_blocked:
        res.violations.append(f"change into a blocked side at {dist:.0f} m")
    if crossing != "none":
      if helper.lane_change_state == starting:
        progress += DT_MDL
      if progress >= CROSS_S * 0.98:
        lane += 1 if crossing == "right" else -1
        res.changes += 1
        crossing = "none"
        if not 0 <= lane < sc.lanes:
          res.violations.append("left the carriageway")
          break
      elif helper.lane_change_state != starting:
        crossing = "none"  # aborted, back to the original lane
    dist -= v * DT_MDL
    t += DT_MDL

  res.final_lane = lane
  return res


SCENARIOS = [
  NavScenario("exit_from_left_lane", "off ramp", "right", start_lane=0, expect_lanes=(3,)),
  NavScenario("exit_already_right", "off ramp", "right", start_lane=3, expect_lanes=(3,)),
  NavScenario("exit_left", "off ramp", "left", start_lane=2, expect_lanes=(0,)),
  NavScenario("exit_slow_driver", "off ramp", "right", start_lane=1, driver_delay_s=6.0, expect_lanes=(3,)),
  NavScenario("exit_forgot_indicator", "off ramp", "right", start_lane=1, driver_delay_s=NEVER, expect_lanes=(1,), expect_missed=True),
  NavScenario("exit_steers_without_indicator", "off ramp", "right", start_lane=2, driver_delay_s=NEVER, steer_without_indicator=True,
              expect_lanes=(2,), expect_missed=True),
  NavScenario("exit_requested_too_late", "off ramp", "right", start_m=95.0, start_lane=2, expect_lanes=(2,), expect_missed=True),
  NavScenario("exit_blocked_then_clear", "off ramp", "right", start_lane=2, occupied=((1600.0, 900.0),), expect_lanes=(3,)),
  NavScenario("exit_blocked_throughout", "off ramp", "right", start_lane=2, occupied=((2500.0, 0.0),), expect_lanes=(2,), expect_missed=True),
  NavScenario("exit_after_toll_gantry", "off ramp", "right", start_lane=2, no_change=((1500.0, 1000.0),), expect_lanes=(3,)),
  NavScenario("exit_two_lane_guidance", "off ramp", "right", start_lane=0, guidance=(False, False, True, True), expect_lanes=(2,)),
  NavScenario("exit_no_overtake_on_approach", "off ramp", "right", start_m=1500.0, start_lane=3, slow_lead=True, expect_lanes=(3,)),
  NavScenario("fork_keep_right", "fork", "slight right", v_kph=100.0, start_lane=1, expect_lanes=(2,)),
  NavScenario("fork_keep_left_guidance", "fork", "slight left", v_kph=100.0, start_lane=3, guidance=(True, True, False, False), expect_lanes=(1,)),
  NavScenario("city_turn_right", "turn", "right", v_kph=60.0, start_m=900.0, lanes=3, start_lane=0, expect_lanes=(2,)),
  NavScenario("city_turn_left", "turn", "left", v_kph=60.0, start_m=900.0, lanes=3, start_lane=2, expect_lanes=(0,)),
  NavScenario("u_turn", "turn", "uturn", v_kph=60.0, start_m=900.0, lanes=3, start_lane=1, expect_lanes=(0,)),
  NavScenario("turn_forgot_indicator", "turn", "left", v_kph=60.0, start_m=900.0, lanes=3, start_lane=2, driver_delay_s=NEVER,
              expect_lanes=(2,), expect_missed=True),
  NavScenario("roundabout_first_exit", "roundabout", "right", v_kph=45.0, start_m=600.0, lanes=2, start_lane=0, expect_lanes=(1,)),
  NavScenario("roundabout_straight_keeps_lane", "roundabout", "straight", v_kph=45.0, start_m=600.0, lanes=2, start_lane=0, expect_lanes=(0,)),
  NavScenario("roundabout_left_exit", "roundabout", "left", v_kph=45.0, start_m=600.0, lanes=2, start_lane=1, expect_lanes=(0,)),
  NavScenario("roundabout_u_turn", "roundabout", "uturn", v_kph=45.0, start_m=600.0, lanes=3, start_lane=2, expect_lanes=(0,)),
]


def check(sc: NavScenario, res: NavResult) -> list[str]:
  problems = list(dict.fromkeys(res.violations))
  if sc.expect_lanes and res.final_lane not in sc.expect_lanes:
    problems.append(f"ended in lane {res.final_lane}, expected {sc.expect_lanes}")
  if res.missed != sc.expect_missed:
    problems.append(f"missed={res.missed}")
  if sc.modifier != "uturn" and res.min_accel < -APPROACH_DECEL_MAX - 1e-6:
    problems.append(f"braked at {res.min_accel:.2f} for the route")
  return problems


def random_scenario(rng: random.Random) -> NavScenario:
  maneuver, modifier = rng.choice([("off ramp", "right"), ("off ramp", "left"), ("fork", "slight right"), ("fork", "slight left"),
                                   ("turn", "right"), ("turn", "left"), ("roundabout", "right"), ("roundabout", "left")])
  highway = maneuver in ("off ramp", "fork")
  lanes = rng.randint(2, 6) if highway else rng.randint(2, 4)
  start = rng.uniform(100.0, 3000.0) if highway else rng.uniform(60.0, 1200.0)
  spans = [(a, a - rng.uniform(50.0, 500.0)) for a in (rng.uniform(0.0, start) for _ in range(rng.randint(0, 3)))]
  return NavScenario(
    "random", maneuver, modifier, v_kph=rng.uniform(80.0, 140.0) if highway else rng.uniform(36.0, 80.0), start_m=start,
    lanes=lanes, start_lane=rng.randrange(lanes), driver_delay_s=rng.choice([0.3, 1.5, 4.0, 10.0, NEVER]),
    driver_signals_final=rng.random() < 0.7, occupied=tuple(spans), slow_lead=rng.random() < 0.3,
    no_change=((start * 0.6, start * 0.4),) if rng.random() < 0.2 else (),
  )


def run_random(count: int, seed: int = 0) -> list[tuple[NavScenario, NavResult]]:
  rng = random.Random(seed)
  return [(sc, run(sc)) for sc in (random_scenario(rng) for _ in range(count))]


def main() -> int:
  failed = 0
  for sc in SCENARIOS:
    res = run(sc)
    problems = check(sc, res)
    failed += bool(problems)
    print(f"{'FAIL' if problems else 'PASS'} {sc.name:32} lane {sc.start_lane}->{res.final_lane} changes={res.changes} "
          + f"missed={res.missed} chimes={res.chimes} min_a={res.min_accel:.2f} {'; '.join(problems)}")
  with ProcessPoolExecutor() as pool:
    rows = [r for part in pool.map(run_random, [250] * 8, range(8)) for r in part]
  bad = [(sc, res) for sc, res in rows if res.violations]
  for sc, res in bad[:5]:
    print("random violation:", sc, res.violations[:2])
  print(f"{len(SCENARIOS) - failed}/{len(SCENARIOS)} scenarios passed, {len(bad)}/{len(rows)} random drives with a violation, "
        + f"{sum(r.changes for _, r in rows)} lane changes")
  return 1 if failed or bad else 0


if __name__ == "__main__":
  raise SystemExit(main())
