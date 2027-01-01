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
from openpilot.selfdrive.heliora.fsd_parity import FSDInputs, FSDOutputs, FSDPlanner, desire_to_nav
from openpilot.selfdrive.heliora.nav_lane_change import Lane, commit_distance_m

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
  hazards: bool = False
  jams: tuple[tuple[float, float, float], ...] = ()  # (from_m, to_m, km/h)
  busy_mid_change_s: float = 0.0       # a car fills the target side this long, once, while the ego is crossing
  cancels_after_s: float = CROSS_S + 1.0  # indicator off this long after the driver switched it on
  distance_noise_m: float = 0.0        # map distance at 1 Hz with this error
  lane_dropout: float = 0.0            # share of frames in which the neighbour lanes flip
  then: NavScenario | None = None      # next maneuver, entered in its start_lane with the same planner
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
  v_end_kph: float = 0.0
  legs: list[tuple[int, bool]] = field(default_factory=list)  # (final lane, missed) of each maneuver
  desires: set[str] = field(default_factory=set)
  violations: list[str] = field(default_factory=list)


def previous_exit_m(sc: NavScenario) -> float:
  """Distance from the exit before ours to ours, with exits a quarter turn apart."""
  return sc.arc_m / {"right": 1, "left": 3, "uturn": 4}.get(sc.modifier, 2)


class Drive:
  """One car, one driver and one planner, kept across consecutive maneuvers."""

  def __init__(self, sc: NavScenario):
    self.planner, self.helper = FSDPlanner(), DesireHelper()
    self.rng = random.Random(sc.name)
    self.res = NavResult()
    self.v, self.t = sc.v_kph * KPH, 0.0
    self.indicator, self.indicator_off_at = "none", 0.0
    self.asked_side, self.asked_since = "none", 0.0
    self.last_chime = -NEVER

  def leg(self, sc: NavScenario) -> None:
    res, helper = self.res, self.helper
    dist, lane = sc.start_m, sc.start_lane
    progress, crossing = 0.0, "none"
    busy_until, busy_done = -NEVER, sc.busy_mid_change_s <= 0.0
    starting = log.LaneChangeState.laneChangeStarting
    final_side = "left" if "left" in sc.modifier or "uturn" in sc.modifier else "right"
    missed = False
    heard, heard_t = dist, -NEVER

    maneuver, modifier, inside = sc.maneuver, sc.modifier, False
    v_max = sc.v_kph * KPH
    while dist > 0.0 or (sc.arc_m > 0.0 and not inside):
      if dist <= 0.0:
        # Into the circle: from here the route's next maneuver is the exit
        res.entry_indicator, res.v_end_kph = self.indicator, self.v / KPH
        maneuver, modifier, inside, dist, final_side = "exit roundabout", "right", True, sc.arc_m, "right"
        v_max, heard_t = self.v, -NEVER
      side_blocked = any(b <= dist <= a for a, b in sc.occupied) or self.t < busy_until
      zone = any(b <= dist <= a for a, b in sc.no_change)
      if self.t - heard_t >= 1.0:
        heard, heard_t = dist + self.rng.uniform(-1.0, 1.0) * sc.distance_noise_m, self.t
      known_dist = heard - self.v * (self.t - heard_t) if sc.distance_noise_m else dist
      flip_left, flip_right = (self.rng.random() < sc.lane_dropout for _ in range(2))
      left_on, right_on = sc.hazards or self.indicator == "left", sc.hazards or self.indicator == "right"
      out = self.planner.update(FSDInputs(
        t_s=self.t, v_ego=self.v, long_active=True, lat_active=True, posted_limit_kph=sc.v_kph,
        nav_desire=desire_to_nav(maneuver, modifier), nav_maneuver_type=maneuver, nav_modifier=modifier, nav_maneuver_m=known_dist,
        nav_lanes=() if inside else tuple(Lane(a, sc.markings[i] if sc.markings else ()) for i, a in enumerate(sc.guidance)),
        lane_to_left=(lane > 0) != flip_left, lane_to_right=(lane < sc.lanes - 1) != flip_right,
        left_blindspot=side_blocked, right_blindspot=side_blocked, no_lane_change_zone=zone,
        left_blinker=left_on, right_blinker=right_on,
        lane_change_active=helper.lane_change_state == starting,
        driver_steer=final_side if sc.steer_without_indicator else "none",
        slower_lead=sc.slow_lead, lead_present=sc.slow_lead, lead_d_rel=80.0, lead_v=self.v - 4.0,
      ))
      if out.lane_change_chime:
        res.chimes += 1
        route = out.nav_phase != "idle"  # overtake offers pace themselves
        if route and self.t - self.last_chime < 2.9 and out.nav_phase != "missed":
          res.violations.append(f"two chimes {self.t - self.last_chime:.1f} s apart")
        self.last_chime = self.t if route else self.last_chime
      missed = missed or out.nav_phase == "missed"
      route_accel = out.a_target if out.a_target < 1e3 else NEVER
      res.min_accel = min(res.min_accel, route_accel)
      if out.desire != "none":
        res.desires.add(out.desire)

      if out.desire in ("turnLeft", "turnRight", "keepLeft", "keepRight") and self.indicator != final_side:
        res.violations.append("route desire without indicator")
      if out.desire == "turnLeft" and "roundabout" in maneuver:
        res.violations.append("left turn into a roundabout")

      self._drive_indicator(sc, out, final_side, inside)
      if inside and self.indicator == "right" and res.exit_signal_m is None:
        res.exit_signal_m = dist

      was = helper.lane_change_state
      cs = SimpleNamespace(vEgo=self.v, leftBlinker=sc.hazards or self.indicator == "left", rightBlinker=sc.hazards or self.indicator == "right",
                           steeringPressed=False, steeringTorque=0.0, brakePressed=False, leftBlindspot=side_blocked, rightBlindspot=side_blocked)
      lc_prob = 0.0 if crossing == "none" else 1.0 - progress / CROSS_S
      hold = out.proposed_lane_change == "none" and out.indicator_is_for_route
      helper.update(cs, True, lc_prob, auto_lane_change_dir="hold" if hold else out.proposed_lane_change, nav_desire=out.desire, follow_indicator=True,
                    left_edge=lane == 0, right_edge=lane == sc.lanes - 1, left_lane=lane > 0, right_lane=lane < sc.lanes - 1)

      # Plant
      if helper.lane_change_state == starting and was != starting:
        crossing = "left" if helper.lane_change_direction == log.LaneChangeDirection.left else "right"
        progress = 0.0
        if self.indicator != crossing:
          res.violations.append(f"crossing {crossing} without indicator at {dist:.0f} m")
        if dist < commit_distance_m(self.v) - 2.0 * sc.distance_noise_m:
          res.violations.append(f"late change at {dist:.0f} m")
        if inside:
          res.violations.append("lane change inside the roundabout")
        if zone or side_blocked:
          res.violations.append(f"change into a blocked side at {dist:.0f} m")
      if crossing != "none":
        if helper.lane_change_state == starting:
          progress += DT_MDL
          if not busy_done and progress > 1.0:
            busy_until, busy_done = self.t + sc.busy_mid_change_s, True
        if progress >= CROSS_S * 0.98:
          lane += 1 if crossing == "right" else -1
          res.changes += 1
          crossing = "none"
          if not 0 <= lane < sc.lanes:
            res.violations.append("left the carriageway")
            break
        elif helper.lane_change_state != starting:
          crossing = "none"  # aborted, back to the original lane
      jam_kph = next((kph for a, b, kph in sc.jams if b <= dist <= a), None)
      if jam_kph is not None:
        self.v += min(1.5, max(-2.0, jam_kph * KPH - self.v)) * DT_MDL
      else:
        self.v = min(v_max, max(0.0, self.v + min(1.0, route_accel) * DT_MDL))
      if self.v < 0.5 and jam_kph is None:
        res.violations.append(f"stopped for the route at {dist:.0f} m")
        break
      dist -= self.v * DT_MDL
      self.t += DT_MDL

    res.final_lane = lane
    if not inside:
      res.v_end_kph = self.v / KPH
    res.missed = missed
    res.legs.append((lane, missed))

  def _drive_indicator(self, sc: NavScenario, out: FSDOutputs, final_side: str, inside: bool) -> None:
    """The driver answers a request after a delay, then cancels once across. They also signal the maneuver itself."""
    want = out.proposed_lane_change
    if want == "none" and out.advisory.endswith("indicator") and sc.driver_signals_final:
      want = final_side
    if out.advisory.endswith("indicator off"):
      self.indicator = "none"
    if inside and want == "right" and self.indicator == "left" and self.asked_side == "right" and self.t - self.asked_since >= sc.driver_delay_s:
      self.indicator = "none"  # the stalk goes straight from left to right
    if want != self.asked_side:
      self.asked_side, self.asked_since = want, self.t
    if self.indicator == "none" and self.asked_side != "none" and self.t - self.asked_since >= sc.driver_delay_s:
      self.indicator = self.asked_side
      self.indicator_off_at = self.t + (sc.cancels_after_s if out.proposed_lane_change != "none" or sc.cancels_after_s < CROSS_S else NEVER)
    elif self.indicator != "none" and self.t > self.indicator_off_at:
      self.indicator, self.asked_side = "none", "none"


def run(sc: NavScenario) -> NavResult:
  drive = Drive(sc)
  leg: NavScenario | None = sc
  while leg is not None:
    drive.leg(leg)
    drive.indicator, drive.asked_side = "none", "none"  # the stalk springs back after the maneuver
    leg = leg.then
  return drive.res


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
  # Things going wrong halfway
  NavScenario("exit_car_appears_mid_change", "off ramp", "right", start_lane=2, busy_mid_change_s=5.0, expect_lanes=(3,)),
  NavScenario("exit_car_stays_mid_change", "off ramp", "right", start_lane=2, busy_mid_change_s=NEVER, expect_lanes=(2,), expect_missed=True),
  NavScenario("exit_driver_cancels_early", "off ramp", "right", start_lane=1, cancels_after_s=1.0, expect_lanes=(3,)),
  NavScenario("exit_hazards_on", "off ramp", "right", start_lane=2, hazards=True, expect_lanes=(2,), expect_missed=True),
  NavScenario("exit_jam_then_free", "off ramp", "right", start_lane=2, jams=((1800.0, 1000.0, 20.0),), expect_lanes=(3,)),
  NavScenario("exit_jam_to_the_gore", "off ramp", "right", start_lane=2, jams=((2400.0, 0.0, 20.0),), expect_lanes=(2,), expect_missed=True),
  # Imperfect inputs
  NavScenario("exit_noisy_map_distance", "off ramp", "right", start_lane=0, distance_noise_m=15.0, expect_lanes=(3,)),
  NavScenario("exit_flickering_lane_lines", "off ramp", "right", start_lane=1, lane_dropout=0.1, expect_lanes=(3,)),
  NavScenario("already_right_with_flicker", "off ramp", "right", start_lane=3, lane_dropout=0.1, distance_noise_m=15.0, expect_lanes=(3,)),
  # Road layouts
  NavScenario("exit_single_lane_road", "off ramp", "right", v_kph=80.0, start_m=900.0, lanes=1, start_lane=0, expect_lanes=(0,)),
  NavScenario("exit_six_lanes_from_far_left", "off ramp", "right", lanes=6, start_lane=0, expect_lanes=(5,)),
  NavScenario("exit_left_with_guidance", "off ramp", "left", start_lane=3, guidance=(True, False, False, False), expect_lanes=(0,)),
  NavScenario("straight_on_out_of_an_exit_lane", "continue", "straight", start_lane=3, guidance=(True, True, True, False), expect_lanes=(2,)),
  NavScenario("motorway_140", "off ramp", "right", v_kph=140.0, start_m=3000.0, start_lane=1, expect_lanes=(3,)),
  NavScenario("turn_at_80", "turn", "right", v_kph=80.0, start_m=1200.0, lanes=3, start_lane=1, expect_lanes=(2,)),
  NavScenario("roundabout_forgot_indicator", "roundabout", "left", v_kph=45.0, start_m=600.0, lanes=2, start_lane=1, driver_delay_s=NEVER,
              expect_lanes=(1,), expect_missed=True),
  # One maneuver straight after another, with the same planner
  NavScenario("exit_then_fork_left", "off ramp", "right", start_lane=2, expect_lanes=(3,),
              then=NavScenario("", "fork", "slight left", v_kph=80.0, start_m=700.0, lanes=2, start_lane=1, expect_lanes=(0,))),
  NavScenario("missed_exit_then_next_exit", "off ramp", "right", start_m=90.0, start_lane=2, expect_lanes=(2,), expect_missed=True,
              then=NavScenario("", "off ramp", "right", start_m=2500.0, start_lane=2, expect_lanes=(3,))),
  NavScenario("roundabout_then_right_turn", "roundabout", "left", v_kph=45.0, start_m=500.0, lanes=2, start_lane=1, expect_lanes=(0,),
              then=NavScenario("", "turn", "right", v_kph=60.0, start_m=500.0, lanes=2, start_lane=0, expect_lanes=(1,))),
]


COMFORT_DECEL = 1.8  # written out, so that changing the planner's limit shows up here
END_SPEED_KPH = {"turn": 30.0, "roundabout": 30.0, "off ramp": 60.0}


def check(sc: NavScenario, res: NavResult) -> list[str]:
  problems = list(dict.fromkeys(res.violations))
  leg: NavScenario | None = sc
  for lane, missed in res.legs:
    assert leg is not None
    if leg.expect_lanes and lane not in leg.expect_lanes:
      problems.append(f"{leg.maneuver}: ended in lane {lane}, expected {leg.expect_lanes}")
    if missed != leg.expect_missed:
      problems.append(f"{leg.maneuver}: missed={missed}")
    last, leg = leg, leg.then
  if leg is not None:
    problems.append("did not reach the last maneuver")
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
  if sc.modifier != "uturn" and res.min_accel < -COMFORT_DECEL - 1e-6:
    problems.append(f"braked at {res.min_accel:.2f} for the route")
  # Slowing for an exit waits for the indicator, so only a driver who signals on request gets there at ramp speed.
  target = END_SPEED_KPH.get(last.maneuver)
  prompt_driver = last.driver_signals_final and last.driver_delay_s <= 2.0 and last.cancels_after_s >= CROSS_S
  if target is not None and prompt_driver and not res.missed and res.v_end_kph > target + 8.0:
    problems.append(f"reached the {last.maneuver} at {res.v_end_kph:.0f} km/h")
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
    no_change=((start * 0.6, start * 0.4),) if rng.random() < 0.2 else (), distance_noise_m=rng.choice([0.0, 0.0, 10.0]),
    lane_dropout=rng.choice([0.0, 0.0, 0.05]), busy_mid_change_s=rng.choice([0.0, 0.0, 4.0]), cancels_after_s=rng.choice([1.0, 5.0, 12.0]),
    arc_m=rng.uniform(35.0, 260.0) if maneuver == "roundabout" and rng.random() < 0.5 else 0.0,
    jams=((start * 0.7, start * 0.5, rng.uniform(5.0, 45.0)),) if rng.random() < 0.2 else (),
  )


def run_random(count: int, seed: int = 0) -> list[tuple[NavScenario, NavResult]]:
  rng = random.Random(seed)
  rows = []
  for sc in (random_scenario(rng) for _ in range(count)):
    res = run(sc)
    if res.min_accel < -COMFORT_DECEL - 1e-6:
      res.violations.append(f"braked at {res.min_accel:.2f} for the route")
    rows.append((sc, res))
  return rows


def main() -> int:
  failed = 0
  for sc in SCENARIOS:
    res = run(sc)
    problems = check(sc, res)
    failed += bool(problems)
    print(f"{'FAIL' if problems else 'PASS'} {sc.name:32} lane {sc.start_lane}->{res.final_lane} changes={res.changes} "
          + f"missed={res.missed} chimes={res.chimes} min_a={res.min_accel:.2f} end={res.v_end_kph:.0f} km/h {'; '.join(problems)}")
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
