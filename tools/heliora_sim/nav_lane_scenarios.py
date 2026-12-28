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
  markings: tuple[tuple[str, ...], ...] = ()  # arrows per lane, with guidance
  arc_m: float = 0.0           # roundabouts: length of the circle between entry and exit
  expect_exit_signal: bool = True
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
  exit_signal_m: float | None = None  # distance before the exit at which the right indicator came on
  entry_indicator: str = "none"
  desires: set[str] = field(default_factory=set)
  violations: list[str] = field(default_factory=list)


def previous_exit_m(sc: NavScenario) -> float:
  """Distance from the exit before ours to ours, with exits a quarter turn apart."""
  return sc.arc_m / {"right": 1, "left": 3, "uturn": 4}.get(sc.modifier, 2)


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

  maneuver, modifier, inside = sc.maneuver, sc.modifier, False
  while dist > 0.0 or (sc.arc_m > 0.0 and not inside):
    if dist <= 0.0:
      # Into the circle: from here the route's next maneuver is the exit
      res.entry_indicator = indicator
      maneuver, modifier, inside, dist, final_side = "exit roundabout", "right", True, sc.arc_m, "right"
    side_blocked = any(b <= dist <= a for a, b in sc.occupied)
    zone = any(b <= dist <= a for a, b in sc.no_change)
    out = planner.update(FSDInputs(
      t_s=t, v_ego=v, long_active=True, lat_active=True, posted_limit_kph=sc.v_kph,
      nav_desire=desire_to_nav(maneuver, modifier), nav_maneuver_type=maneuver, nav_modifier=modifier, nav_maneuver_m=dist,
      nav_lanes=() if inside else tuple(Lane(a, sc.markings[i] if sc.markings else ()) for i, a in enumerate(sc.guidance)),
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
    if out.advisory.endswith("indicator off"):
      indicator = "none"
    if inside and want == "right" and indicator == "left" and asked_side == "right" and asked_since is not None \
       and t - asked_since >= sc.driver_delay_s:
      indicator = "none"  # the stalk goes straight from left to right
    if inside and indicator == "right" and res.exit_signal_m is None:
      res.exit_signal_m = dist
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
      if inside:
        res.violations.append("lane change inside the roundabout")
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


THREE_LANES = (("left", "straight"), ("straight",), ("straight", "right"))
THREE_RIGHT_EXIT = (("left", "straight"), ("straight",), ("straight",))  # a separate exit takes the right turns
TWO_LANES = (("left", "straight"), ("straight", "right"))
TWO_RIGHT_EXIT = (("left", "straight"), ("straight",))
THREE_INTO_TWO = (("left", "straight"), ("straight",), ("right",))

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
  *(NavScenario(f"roundabout3_{name}_from_lane{start}", "roundabout", modifier, v_kph=60.0, start_m=700.0, lanes=3, start_lane=start,
                guidance=guidance, markings=markings, arc_m=arc_m, expect_lanes=(goal[start],))
    for name, modifier, guidance, markings, arc_m, goal in (
      ("right", "right", (False, False, True), THREE_LANES, 45.0, (2, 2, 2)),
      ("left", "left", (True, True, False), THREE_LANES, 200.0, (0, 0, 0)),  # guidance alone would allow the center lane
      ("u_turn", "uturn", (True, False, False), THREE_LANES, 260.0, (0, 0, 0)),
      ("straight", "straight", (True, True, True), THREE_LANES, 130.0, (0, 1, 2)),
      ("straight_into_two", "straight", (True, True, False), THREE_INTO_TWO, 130.0, (0, 1, 1)),
      ("straight_into_two_marked", "straight", (True, True, True), THREE_INTO_TWO, 130.0, (0, 1, 1)),
    ) for start in range(3)),
  *(NavScenario(f"roundabout2_{name}_from_lane{start}", "roundabout", modifier, v_kph=50.0, start_m=600.0, lanes=2, start_lane=start,
                guidance=(True, True), markings=markings, arc_m=arc_m, expect_lanes=(goal[start],))
    for name, modifier, markings, arc_m, goal in (
      ("right", "right", TWO_LANES, 35.0, (1, 1)),
      ("left", "left", TWO_LANES, 140.0, (0, 0)),
      ("u_turn", "uturn", TWO_LANES, 180.0, (0, 0)),
      ("straight", "straight", TWO_LANES, 90.0, (0, 1)),
      ("straight_beside_right_exit", "straight", TWO_RIGHT_EXIT, 90.0, (0, 1)),
      ("left_beside_right_exit", "left", TWO_RIGHT_EXIT, 140.0, (0, 0)),
    ) for start in range(2)),
  # Right turns that use the separate exit never enter the circle
  *(NavScenario(f"right_exit{len(markings)}_from_lane{start}", "roundabout", "right", v_kph=50.0, start_m=600.0, lanes=len(markings), start_lane=start,
                guidance=(True,) * len(markings), markings=markings, expect_lanes=(len(markings) - 1,))
    for markings in (TWO_RIGHT_EXIT, THREE_RIGHT_EXIT) for start in range(len(markings))),
  *(NavScenario(f"right_exit_as_own_step_from_lane{start}", "turn", "slight right", v_kph=50.0, start_m=600.0, lanes=2, start_lane=start, expect_lanes=(1,))
    for start in range(2)),
  NavScenario("roundabout3_into_two_forgot_indicator", "roundabout", "straight", v_kph=60.0, start_m=700.0, lanes=3, start_lane=2,
              driver_delay_s=NEVER, guidance=(True, True, False), markings=THREE_INTO_TWO, arc_m=130.0, expect_lanes=(2,), expect_missed=True,
              expect_exit_signal=False),
]


def check(sc: NavScenario, res: NavResult) -> list[str]:
  problems = list(dict.fromkeys(res.violations))
  if sc.expect_lanes and res.final_lane not in sc.expect_lanes:
    problems.append(f"ended in lane {res.final_lane}, expected {sc.expect_lanes}")
  if res.missed != sc.expect_missed:
    problems.append(f"missed={res.missed}")
  if sc.arc_m > 0.0:
    if not sc.expect_exit_signal:
      if res.exit_signal_m is not None:
        problems.append("signaled an exit this lane may not take")
    elif res.exit_signal_m is None:
      problems.append("left the roundabout without signaling")
    elif sc.modifier != "right" and res.exit_signal_m > previous_exit_m(sc):
      problems.append(f"signaled {res.exit_signal_m:.0f} m before the exit, ahead of the previous one")
    if sc.expect_exit_signal and res.entry_indicator != {"right": "right", "left": "left", "uturn": "left"}.get(sc.modifier, "none"):
      problems.append(f"entered with indicator {res.entry_indicator}")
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
