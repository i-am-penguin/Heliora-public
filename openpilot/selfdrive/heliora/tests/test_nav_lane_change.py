"""Route lane changes: planner rules, closed-loop scenarios, and the navd / runtime path that feeds them."""
import itertools
import unittest
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, patch

import openpilot.cereal.messaging as messaging
from openpilot.selfdrive.heliora.fsd_parity import COMFORT_JERK, PLANNER_DT_S, FSDInputs, FSDPlanner
from openpilot.selfdrive.heliora.fsd_runtime import FSDRuntime
from openpilot.selfdrive.heliora.nav_lane_change import (
  APPROACH_DECEL_MAX, COMMIT_MIN_M, Kind, Lane, NavLaneChangePlanner, NavLaneInputs, Phase, Steady, adjacent_lane_ok, classify, commit_distance_m,
  format_distance, planning_horizon_m, signal_distance_m,
)
from openpilot.selfdrive.heliora.offline_nav import RoutePlan, RouteStep, UAEOfflineRouter, is_maneuver, maneuver_legs
from openpilot.selfdrive.navigation.navd import RouteEngine, set_banner
from tools.heliora_sim.nav_lane_scenarios import SCENARIOS, check, run, run_random

V120 = 120.0 / 3.6

# Two straight road nodes, then an exit, then the destination, heading east along the equator of the test world.
GRAPH = {
  "nodes": [{"id": n, "lat": 25.0, "lon": 55.0 + 0.01 * i} for i, n in enumerate("abcd")] + [{"id": "e", "lat": 24.995, "lon": 55.035}],
  "edges": [
    {"from": "a", "to": "b", "bidirectional": False},
    {"from": "b", "to": "c", "bidirectional": False},
    {"from": "c", "to": "d", "bidirectional": False},
    {"from": "d", "to": "e", "bidirectional": False, "maneuver_type": "off ramp", "maneuver_modifier": "right", "name": "Exit 41"},
  ],
}


def plan_route():
  router = UAEOfflineRouter(GRAPH)
  steps = []
  for a in "abcd":
    edge, node = router.adj[a][0], router.nodes[a]
    steps.append(RouteStep(a, node.lat, node.lon, edge.distance_m, edge.distance_m / 30.0, edge.maneuver_type, edge.maneuver_modifier, edge.name))
  end = router.nodes["e"]
  steps.append(RouteStep("e", end.lat, end.lon, 0.0, 0.0, "arrive", "straight", "Arrive"))
  return router, RoutePlan(steps=steps, geometry=[(s.lon, s.lat) for s in steps])


class TestClassify(unittest.TestCase):
  def test_kinds_and_sides(self):
    for args, expected in (
      (("off ramp", "slight right"), (Kind.EXIT, "right")),
      (("off ramp", "left"), (Kind.EXIT, "left")),
      (("off ramp", ""), (Kind.EXIT, "right")),
      (("off ramp", "", "turnLeft"), (Kind.EXIT, "left")),  # Tesla map CAN has no modifier
      (("turn", "uturn"), (Kind.TURN, "left")),
      (("fork", "slight left"), (Kind.FORK, "left")),
      (("roundabout", "straight"), (Kind.ROUNDABOUT, "none")),
      (("roundabout", "slight right"), (Kind.ROUNDABOUT, "none")),
      (("roundabout", "left"), (Kind.ROUNDABOUT, "left")),
      (("exit roundabout", "left"), (Kind.ROUNDABOUT_EXIT, "right")),
      (("continue", "slight left"), (Kind.THROUGH, "none")),
      (("arrive", "right"), (Kind.NONE, "none")),
      (("depart", ""), (Kind.NONE, "none")),
      ((None, None, None), (Kind.NONE, "none")),
      (("uturn", ""), (Kind.TURN, "left")),
      (("turn", "u-turn"), (Kind.TURN, "left")),
      (("turn", ""), (Kind.THROUGH, "none")),
      (("end of road", "sharp right"), (Kind.TURN, "right")),
      (("continue", "left"), (Kind.TURN, "left")),
      (("continue", "straight"), (Kind.THROUGH, "none")),
      (("exit", ""), (Kind.EXIT, "right")),
      (("on ramp", "left"), (Kind.EXIT, "left")),
      (("rotary", "right"), (Kind.ROUNDABOUT, "right")),
      (("exit rotary", ""), (Kind.ROUNDABOUT_EXIT, "right")),
      (("roundabout", "", "keepRight"), (Kind.ROUNDABOUT, "none")),
      (("roundabout", "", "turnRight"), (Kind.ROUNDABOUT, "right")),
      (("roundabout", "left", "keepRight"), (Kind.ROUNDABOUT, "left")),
      (("merge", "slight left"), (Kind.MERGE, "left")),
      (("merge", ""), (Kind.NONE, "none")),
      (("fork", ""), (Kind.THROUGH, "none")),
    ):
      with self.subTest(args=args):
        self.assertEqual(classify(*args), expected)

  def test_missing_or_odd_guidance(self):
    for args, expected in (
      ((None, None, None), (Kind.NONE, "none")),
      (("off ramp", None), (Kind.EXIT, "right")),
      (("turn", ""), (Kind.THROUGH, "none")),  # no side given: never guess one
      (("fork", "straight"), (Kind.THROUGH, "none")),
      (("merge", "slight left"), (Kind.MERGE, "left")),
      (("merge", ""), (Kind.NONE, "none")),
      (("continue", "right"), (Kind.TURN, "right")),
      (("continue", "uturn"), (Kind.TURN, "left")),
      (("uturn", ""), (Kind.TURN, "left")),
      (("turn", "u-turn"), (Kind.TURN, "left")),
      (("end of road", "right"), (Kind.TURN, "right")),
      (("exit", "slight left"), (Kind.EXIT, "left")),
      (("turn", "", "turnRight"), (Kind.TURN, "right")),
      (("turn", "left", "turnRight"), (Kind.TURN, "left")),  # the modifier wins over the fallback
      (("OFF RAMP", " Right "), (Kind.EXIT, "right")),
      (("something new", "left"), (Kind.THROUGH, "none")),
    ):
      with self.subTest(args=args):
        self.assertEqual(classify(*args), expected)

  def test_distance_text_is_metric(self):
    self.assertEqual([format_distance(d) for d in (1240.0, 640.0, 87.0, 3.0)], ["1.2 km", "600 m", "80 m", "10 m"])


class TestNeighbourLane(unittest.TestCase):
  def test_lane_shoulder_and_edge(self):
    self.assertTrue(adjacent_lane_ok(1.8, 5.4))
    self.assertTrue(adjacent_lane_ok(-1.8, -5.4, -9.0, 0.1))
    self.assertFalse(adjacent_lane_ok(1.8, 4.8, 4.9, 0.1))   # 3 m paved shoulder that ends at the barrier
    self.assertTrue(adjacent_lane_ok(1.8, 5.45, 5.6, 0.1))   # full-width outer lane without a shoulder
    self.assertFalse(adjacent_lane_ok(1.8, 5.4, 3.0, 0.1))   # barrier inside the "lane"
    self.assertFalse(adjacent_lane_ok(1.8, 3.0))
    self.assertFalse(adjacent_lane_ok(1.8, float("nan")))
    self.assertFalse(adjacent_lane_ok(float("nan"), 5.4))
    self.assertFalse(adjacent_lane_ok(1.8, 6.8))              # two lanes away
    self.assertTrue(adjacent_lane_ok(1.8, 4.8, 6.0, 0.1))    # narrow lane with room beyond it
    self.assertTrue(adjacent_lane_ok(1.8, 4.8, 5.5, 0.1))
    for edge, std in ((float("nan"), 0.1), (4.9, None), (4.9, 0.6), (None, 0.1)):  # an unknown edge proves nothing
      self.assertTrue(adjacent_lane_ok(1.8, 4.8, edge, std))

  def test_width_limits(self):
    for width, ok in ((2.5, False), (2.7, True), (4.7, True), (4.9, False)):
      for sign in (1.0, -1.0):
        with self.subTest(width=width, sign=sign):
          self.assertEqual(adjacent_lane_ok(sign * 1.8, sign * (1.8 + width)), ok)

  def test_an_unreliable_road_edge_is_ignored(self):
    for edge, std in ((None, None), (3.0, None), (3.0, 0.6), (3.0, float("nan")), (float("nan"), 0.1)):
      with self.subTest(edge=edge, std=std):
        self.assertTrue(adjacent_lane_ok(1.8, 5.4, edge, std))
    self.assertFalse(adjacent_lane_ok(1.8, 5.4, 3.0, 0.4))
    self.assertFalse(adjacent_lane_ok(float("inf"), 5.4))

  def test_narrow_lane_with_space_beyond_is_a_lane(self):
    self.assertTrue(adjacent_lane_ok(1.8, 4.8, 8.0, 0.1))


class TestPlannerRules(unittest.TestCase):
  def step(self, planner, t, **kw):
    base: dict[str, Any] = {"t": t, "v_ego": V120, "maneuver_type": "off ramp", "modifier": "right", "distance_m": 800.0, "lane_right": True}
    return planner.update(NavLaneInputs(**(base | kw)))

  def test_nothing_far_from_the_maneuver(self):
    plan = self.step(NavLaneChangePlanner(), 0.0, distance_m=5000.0)
    self.assertEqual((plan.proposal, plan.desire, plan.advisory, plan.hold_other_changes), ("none", "none", "", False))

  def test_reminders_are_bounded(self):
    p = NavLaneChangePlanner()
    chimes = sum(self.step(p, i * 0.05, distance_m=1200.0).chime for i in range(2000))  # 100 s stuck at the same distance
    self.assertEqual(chimes, 3)

  def test_blocked_side_asks_for_nothing(self):
    plan = self.step(NavLaneChangePlanner(), 0.0, right_occupied=True, right_indicator=True)
    self.assertEqual((plan.proposal, plan.chime), ("none", False))
    self.assertIn("occupied", plan.advisory)

  def test_opposite_or_hazard_indicator_is_not_contradicted(self):
    for kw in ({"left_indicator": True}, {"left_indicator": True, "right_indicator": True}):
      self.assertEqual(self.step(NavLaneChangePlanner(), 0.0, **kw).proposal, "none")

  def test_lane_flicker_near_gore_does_not_undo_the_exit(self):
    p = NavLaneChangePlanner()
    commit = commit_distance_m(V120)
    self.step(p, 0.0, distance_m=commit + 20.0, lane_right=False, right_indicator=True)
    self.step(p, 0.1, distance_m=commit - 1.0, lane_right=False, right_indicator=True)
    for i in range(20):
      plan = self.step(p, 0.2 + i * 0.05, distance_m=commit - 2.0 - i, lane_right=True, right_indicator=True)
    self.assertEqual((plan.missed, plan.proposal, plan.desire), (False, "none", "keepRight"))

  def test_new_maneuver_clears_missed(self):
    p = NavLaneChangePlanner()
    self.assertTrue(self.step(p, 0.0, distance_m=50.0).missed)
    self.assertFalse(self.step(p, 1.0, distance_m=1200.0).missed)

  def test_low_speed_leaves_it_to_the_driver(self):
    plan = self.step(NavLaneChangePlanner(), 0.0, v_ego=5.0, distance_m=120.0)
    self.assertEqual(plan.proposal, "none")
    self.assertIn("move to the right lane", plan.advisory)

  def test_roundabout_never_turns_left_into_the_circle(self):
    for modifier in ("left", "uturn"):
      plan = self.step(NavLaneChangePlanner(), 0.0, maneuver_type="roundabout", modifier=modifier, distance_m=20.0, v_ego=8.0,
                       lane_right=False, left_indicator=True)
      self.assertEqual(plan.desire, "keepRight")

  def test_guidance_all_lanes_active(self):
    plan = self.step(NavLaneChangePlanner(), 0.0, lanes=(Lane(True), Lane(True)), lane_left=True)
    self.assertEqual(plan.proposal, "none")

  def test_commit_zone_has_a_floor(self):
    self.assertEqual(commit_distance_m(0.0), COMMIT_MIN_M)


  def test_numbers_the_driver_feels(self):
    """Written out on purpose: a change to any of these is a change to how the car behaves."""
    self.assertEqual([commit_distance_m(v) for v in (10.0, 20.0, 40.0)], [40.0, 60.0, 120.0])
    self.assertAlmostEqual(planning_horizon_m(30.0, 1), 450.0)
    self.assertAlmostEqual(planning_horizon_m(30.0, 3), 1170.0)
    self.assertEqual((planning_horizon_m(2.0, 1), planning_horizon_m(40.0, 6)), (150.0, 2000.0))
    self.assertEqual([signal_distance_m(Kind.TURN, v) for v in (8.0, 20.0)], [60.0, 100.0])
    self.assertAlmostEqual(signal_distance_m(Kind.EXIT, V120), 344.4, delta=0.1)
    self.assertAlmostEqual(signal_distance_m(Kind.EXIT, 60.0 / 3.6), 83.3, delta=0.1)

  def times(self, seconds, **kw):
    """Times of the chimes while stuck in one situation."""
    p = NavLaneChangePlanner()
    return [round(i * 0.05, 2) for i in range(int(seconds / 0.05)) if self.step(p, i * 0.05, **kw).chime]

  def test_reminder_timing(self):
    self.assertEqual(self.times(60.0, distance_m=1200.0), [0.0, 8.0, 16.0])
    self.assertEqual(self.times(60.0, distance_m=300.0), [0.0, 8.0, 16.0])  # urgent from the start, so no extra one
    self.assertEqual(self.times(8.0, distance_m=1200.0, driver_steer="right"), [0.0, 3.0, 6.0])
    self.assertEqual(self.times(8.0, distance_m=1200.0, driver_steer="left"), [0.0])

  def test_one_urgent_reminder_when_time_runs_short(self):
    p = NavLaneChangePlanner()
    chimes, texts = [], {}
    for i in range(2400):
      d = 1700.0 - 1.0 * i  # 20 m/s
      if d < 70.0:
        break
      plan = self.step(p, i * 0.05, v_ego=20.0, distance_m=d)
      texts[d] = plan.advisory
      if plan.chime:
        chimes.append(d)
    self.assertEqual(len(chimes), 4)
    self.assertAlmostEqual(chimes[3], 60.0 + 4 * 7.0 * 20.0, delta=2.0)
    self.assertFalse(texts[700.0].endswith("now"))
    self.assertTrue(texts[600.0].endswith("tap right indicator now"))

  def test_never_two_chimes_within_three_seconds(self):
    """The side fills and clears, and the maneuver changes, all just after a chime."""
    p = NavLaneChangePlanner()
    chimes = []
    for i in range(400):
      t = i * 0.05
      plan = self.step(p, t, distance_m=1200.0, right_occupied=0.5 < t < 1.0, modifier="right" if t < 1.5 else "left", lane_left=True)
      if plan.chime:
        chimes.append(t)
    self.assertGreaterEqual(min(b - a for a, b in itertools.pairwise(chimes)), 3.0 - 1e-6)

  def test_signal_reminders_for_the_maneuver_itself(self):
    p = NavLaneChangePlanner()
    chimes = []
    for d in range(250, 0, -1):  # 20 m/s, already in the right lane
      plan = self.step(p, (250 - d) * 0.05, maneuver_type="turn", v_ego=20.0, distance_m=float(d), lane_right=False)
      self.assertEqual(plan.advisory.endswith("tap right indicator"), d <= 100)
      if plan.chime:
        chimes.append(d)
    self.assertEqual(len(chimes), 2)
    self.assertEqual(chimes[0], 100)
    self.assertLessEqual(chimes[1], 50)

  def test_opposite_indicator_silences_the_signal_reminder(self):
    for kw in ({"left_indicator": True}, {"left_indicator": True, "right_indicator": True}):
      plan = self.step(NavLaneChangePlanner(), 0.0, distance_m=60.0, lane_right=False, **kw)
      self.assertEqual((plan.chime, plan.desire, plan.a_approach), (False, "none", float("inf")))
      self.assertNotIn("tap", plan.advisory)

  def test_slowing_starts_late_and_stays_gentle(self):
    p = NavLaneChangePlanner()
    accel = {}
    for d in range(400, 0, -5):
      accel[d] = self.step(p, (400 - d) * 0.01, maneuver_type="turn", modifier="right", v_ego=20.0, distance_m=float(d), lane_right=False).a_approach
    # (20^2 - 8.33^2) / (2 * 1.2) = 138 m
    self.assertEqual([d for d, a in accel.items() if a < 0.0][0], 135)
    self.assertAlmostEqual(accel[135], -1.224, delta=0.001)
    self.assertEqual(min(accel.values()), -1.8)

  def test_slowing_holds_the_target_speed(self):
    p = NavLaneChangePlanner()
    self.step(p, 0.0, maneuver_type="turn", v_ego=20.0, distance_m=100.0, lane_right=False)
    turn: dict[str, Any] = {"maneuver_type": "turn", "distance_m": 60.0, "lane_right": False}
    self.assertAlmostEqual(self.step(p, 1.0, v_ego=30.0 / 3.6, **turn).a_approach, 0.0, delta=1e-6)
    self.assertAlmostEqual(self.step(p, 1.1, v_ego=30.0 / 3.6 - 1.0, **turn).a_approach, 0.5, delta=1e-6)
    self.assertAlmostEqual(self.step(p, 1.2, v_ego=2.0, **turn).a_approach, 1.0, delta=1e-6)
    self.assertLess(self.step(p, 1.3, v_ego=9.0, **turn).a_approach, 0.0)

  def test_exit_slows_only_while_signalled(self):
    p = NavLaneChangePlanner()
    kw: dict[str, Any] = {"distance_m": 250.0, "lane_right": False}
    self.assertLess(self.step(p, 0.0, right_indicator=True, **kw).a_approach, -1.2)
    self.assertEqual(self.step(p, 0.1, **kw).a_approach, float("inf"))
    self.assertEqual(self.step(p, 0.2, right_indicator=True, left_indicator=True, **kw).a_approach, float("inf"))

  def test_forks_and_merges_never_slow_the_car(self):
    for kind in ("fork", "merge"):
      plan = self.step(NavLaneChangePlanner(), 0.0, maneuver_type=kind, distance_m=60.0, lane_right=False, right_indicator=True)
      self.assertEqual((plan.a_approach, plan.desire), (float("inf"), "keepRight"))

  def test_desires(self):
    for mtype, modifier, v, desire in (
      ("turn", "left", 10.0, "turnLeft"), ("turn", "right", 10.0, "turnRight"), ("turn", "right", 15.0, "none"),
      ("off ramp", "left", 30.0, "keepLeft"), ("fork", "slight left", 30.0, "keepLeft"), ("roundabout", "right", 8.0, "turnRight"),
    ):
      with self.subTest((mtype, modifier, v)):
        side = {"left_indicator": "left" in modifier, "right_indicator": "left" not in modifier}
        near: dict[str, Any] = {"maneuver_type": mtype, "modifier": modifier, "v_ego": v, "lane_right": False}
        self.assertEqual(self.step(NavLaneChangePlanner(), 0.0, distance_m=30.0, **near, **side).desire, desire)
        self.assertEqual(self.step(NavLaneChangePlanner(), 0.0, distance_m=30.0, **near).desire, "none")
        self.assertEqual(self.step(NavLaneChangePlanner(), 0.0, distance_m=max(60.0, 4.0 * v) + 1.0, **near, **side).desire, "none")

  def test_labels(self):
    for mtype, modifier, text in (
      ("off ramp", "right", "Exit right in 100 m"), ("fork", "slight left", "Keep left in 100 m"), ("merge", "slight left", "Merge left in 100 m"),
      ("turn", "left", "Turn left in 100 m"), ("roundabout", "straight", "Roundabout in 100 m"), ("exit roundabout", "", "Leave the roundabout"),
    ):
      plan = self.step(NavLaneChangePlanner(), 0.0, maneuver_type=mtype, modifier=modifier, distance_m=105.0, v_ego=10.0, lane_right=False)
      self.assertTrue(plan.advisory.startswith(text), plan.advisory)
    plan = self.step(NavLaneChangePlanner(), 0.0, maneuver_type="continue", modifier="straight", lanes=(Lane(True), Lane(False)), distance_m=105.0,
                     v_ego=10.0, lane_right=False, lane_left=True)
    self.assertTrue(plan.advisory.startswith("Continue straight in 100 m: tap left"), plan.advisory)

  def test_missed_text_names_the_maneuver_and_a_fork_is_never_missed(self):
    for mtype, modifier, text in (("off ramp", "right", "Exit missed"), ("turn", "right", "Turn missed"), ("roundabout", "right", "Lane missed")):
      plan = self.step(NavLaneChangePlanner(), 0.0, maneuver_type=mtype, modifier=modifier, distance_m=30.0, v_ego=10.0)
      self.assertEqual((plan.missed, plan.phase, plan.proposal, plan.chime), (True, Phase.MISSED, "none", True))
      self.assertTrue(plan.advisory.startswith(text), plan.advisory)
    p = NavLaneChangePlanner()
    self.assertFalse(self.step(p, 0.0, maneuver_type="fork", modifier="slight right", distance_m=90.0).missed)

  def test_overtakes_are_held_back_near_the_maneuver(self):
    self.assertFalse(self.step(NavLaneChangePlanner(), 0.0, v_ego=20.0, distance_m=1300.0, lane_right=False).hold_other_changes)
    self.assertTrue(self.step(NavLaneChangePlanner(), 0.0, v_ego=20.0, distance_m=1200.0, lane_right=False).hold_other_changes)

  def cross(self, p, t, side, occupied=False, **kw):
    """Four seconds of crossing, then the wait until the next change may start."""
    ind = {f"{side}_indicator": True}
    self.step(p, t, **ind, **kw)
    for i in range(1, 81):
      plan = self.step(p, t + i * 0.05, lane_change_active=True, **ind, **kw, **({f"{side}_occupied": True} if occupied else {}))
      self.assertEqual((plan.phase, plan.proposal), (Phase.CHANGING, "none"))
    for i in range(81, 140):
      plan = self.step(p, t + i * 0.05, **kw)
      self.assertEqual(plan.proposal, "none")
      self.assertFalse(plan.chime)
    return t + 7.2

  def test_guidance_counts_lanes_across_changes(self):
    """Five lanes, the route uses the second from the right. The lane index has to survive seeing lanes on both sides."""
    p = NavLaneChangePlanner()
    lanes = (Lane(False), Lane(False), Lane(False), Lane(True), Lane(False))
    kw: dict[str, Any] = {"lanes": lanes, "distance_m": 1200.0}
    t = 0.0
    for lane in range(3):
      self.assertEqual(self.step(p, t, lane_left=lane > 0, **kw).proposal, "right", lane)
      t = self.cross(p, t, "right", lane_left=True, **kw)
    plan = self.step(p, t, lane_left=True, **kw)
    self.assertEqual((plan.proposal, plan.phase), ("none", Phase.IN_POSITION))
    # Overshooting to the edge is corrected
    for i in range(40):
      plan = self.step(p, t + 1.0 + i * 0.05, lane_left=True, **(kw | {"lane_right": False}))
    self.assertEqual(plan.proposal, "left")

  def test_an_aborted_change_does_not_count(self):
    p = NavLaneChangePlanner()
    kw: dict[str, Any] = {"lanes": (Lane(False), Lane(True)), "distance_m": 450.0}
    self.assertEqual(self.step(p, 0.0, **kw).proposal, "right")
    t = self.cross(p, 0.0, "right", occupied=True, **kw)
    self.assertEqual(self.step(p, t, **kw).proposal, "right")
    t = self.cross(p, t, "right", **(kw | {"lane_left": True, "lane_right": False}))
    self.assertEqual(self.step(p, t, **(kw | {"lane_left": True, "lane_right": False})).proposal, "none")

  def test_an_aborted_fork_change_is_offered_again(self):
    for side in ("left", "right"):
      p = NavLaneChangePlanner()
      kw: dict[str, Any] = {"maneuver_type": "fork", "modifier": f"slight {side}", "distance_m": 300.0, "lane_left": True}
      self.step(p, 0.0, **kw)
      t = self.cross(p, 0.0, side, occupied=True, **kw)
      self.assertEqual(self.step(p, t, **kw).proposal, side)

  def test_lane_index_with_no_neighbors_in_view(self):
    """Two lanes in the guidance but none visible: the position is unknown, so follow the maneuver side."""
    p = NavLaneChangePlanner()
    lanes = (Lane(False), Lane(True))
    self.assertEqual(self.step(p, 0.0, lanes=lanes, lane_right=False, distance_m=300.0).proposal, "right")

  def test_straight_over_a_roundabout_slows_without_a_signal(self):
    plan = self.step(NavLaneChangePlanner(), 0.0, maneuver_type="roundabout", modifier="straight", v_ego=15.0, distance_m=50.0)
    self.assertLess(plan.a_approach, -1.2)
    self.assertEqual((plan.desire, plan.chime), ("none", False))

  def test_roundabout_chimes_wait_for_the_gap_too(self):
    """A lane reminder just before the entry, then the exit signal in a small circle, then an indicator that should be off."""
    for mtype, modifier, kw in (("exit roundabout", "right", {}), ("roundabout", "straight", {"right_indicator": True})):
      p = NavLaneChangePlanner()
      chimes = []
      for i in range(120):
        t = i * 0.05
        if t < 0.1:
          plan = self.step(p, t, maneuver_type="turn", v_ego=10.0, distance_m=200.0)
        else:
          plan = self.step(p, t, maneuver_type=mtype, modifier=modifier, v_ego=10.0, distance_m=12.0, lane_right=False, **kw)
          self.assertIn("indicator", plan.advisory)  # the text does not wait
        if plan.chime:
          chimes.append(round(t, 2))
      self.assertEqual(chimes[:2], [0.0, 3.0], mtype)

  def test_signal_reminder_waits_for_the_gap_after_a_lane_reminder(self):
    p = NavLaneChangePlanner()
    chimes = []
    for i in range(140):
      t = i * 0.05
      # The outer lane ends one second in, so the request turns into the one for the turn itself.
      plan = self.step(p, t, maneuver_type="turn", v_ego=10.0, distance_m=59.0 if t > 1.0 else 200.0, lane_right=t < 0.1)
      if plan.chime:
        chimes.append(round(t, 2))
    self.assertEqual(len(chimes), 2)
    self.assertAlmostEqual(chimes[1], 3.0, delta=0.06)

  def test_a_car_on_the_other_side_does_not_undo_a_change(self):
    for side, other in (("right", "left"), ("left", "right")):
      p = NavLaneChangePlanner()
      kw: dict[str, Any] = {"maneuver_type": "fork", "modifier": f"slight {side}", "distance_m": 300.0, "lane_left": True, f"{other}_occupied": True}
      self.assertEqual(self.step(p, 0.0, **kw).proposal, side)
      t = self.cross(p, 0.0, side, **kw)
      self.assertEqual(self.step(p, t, **kw).proposal, "none", "one change is enough for a fork")

  def test_unknown_lane_with_guidance(self):
    lanes = (Lane(True), Lane(True), Lane(False), Lane(False))
    both: dict[str, Any] = {"lanes": lanes, "lane_left": True}
    straight = self.step(NavLaneChangePlanner(), 0.0, maneuver_type="continue", modifier="straight", **both)
    self.assertEqual(straight.proposal, "none")  # not worth guessing
    fork = self.step(NavLaneChangePlanner(), 0.0, maneuver_type="fork", modifier="slight left", **both)
    self.assertEqual(fork.proposal, "left")

  def test_guidance_that_changes_lane_count_starts_over(self):
    p = NavLaneChangePlanner()
    self.step(p, 0.0, lanes=(Lane(True), Lane(False)), lane_right=True, maneuver_type="fork", modifier="slight left")
    plan = self.step(p, 0.1, lanes=(Lane(False), Lane(False), Lane(True)), lane_left=False, lane_right=True, maneuver_type="fork", modifier="slight right")
    self.assertEqual(plan.proposal, "right")
    single = self.step(NavLaneChangePlanner(), 0.0, lanes=(Lane(True),), lane_right=False)
    self.assertEqual(single.proposal, "none")

  def test_nothing_without_a_usable_maneuver(self):
    for kw in ({"maneuver_type": "arrive"}, {"distance_m": float("inf")}, {"distance_m": float("nan")}, {"maneuver_type": "continue", "modifier": ""}):
      plan = self.step(NavLaneChangePlanner(), 0.0, **kw)
      self.assertEqual((plan.kind, plan.advisory, plan.hold_other_changes), (Kind.NONE, "", False))

  def test_new_maneuver_is_recognized(self):
    """Same kind and side: only a jump in distance shows that it is another one. Map noise does not."""
    p = NavLaneChangePlanner()
    self.assertTrue(self.step(p, 0.0, distance_m=50.0).missed)
    self.assertTrue(self.step(p, 0.1, distance_m=140.0).missed)
    self.assertFalse(self.step(p, 0.2, distance_m=250.0).missed)
    p = NavLaneChangePlanner()
    self.assertTrue(self.step(p, 0.0, distance_m=50.0).missed)
    self.assertFalse(self.step(p, 0.1, distance_m=60.0, maneuver_type="fork", modifier="slight left").missed)

  def test_steady(self):
    s = Steady(0.3, 1.0)
    self.assertTrue(s.update(True, 0.0))
    seen = [s.update(False, i * 0.1) for i in range(1, 12)]
    self.assertEqual(seen.index(False), 9)
    seen = [s.update(True, 1.1 + i * 0.1) for i in range(1, 6)]
    self.assertIn(seen.index(True), (2, 3))

  def test_steady_recovers_from_a_wrong_start_despite_flicker(self):
    s = Steady(0.3, 1.0)
    s.update(True, 0.0)
    values = [s.update(i % 15 == 0, i * 0.05) for i in range(1, 60)]
    self.assertFalse(values[-1])


def near(planner, t=0.0, **kw):
  """An exit on the right, 800 m ahead at 120 km/h, with a lane to move into."""
  base: dict[str, Any] = {"t": t, "v_ego": V120, "maneuver_type": "off ramp", "modifier": "right", "distance_m": 800.0, "lane_right": True}
  return planner.update(NavLaneInputs(**(base | kw)))


def hold(planner, t0, seconds, **kw):
  plan = None
  for i in range(round(seconds / 0.05) + 1):
    plan = near(planner, t0 + i * 0.05, **kw)
  return plan


class TestLaneRequests(unittest.TestCase):
  def test_each_reason_to_wait_on_both_sides(self):
    for side, other in (("right", "left"), ("left", "right")):
      base = {"modifier": side, f"lane_{side}": True, f"lane_{other}": True}
      for name, kw, phase, text in (
        ("free", {}, Phase.WAIT_INDICATOR, f"tap {side} indicator"),
        ("signaled", {f"{side}_indicator": True}, Phase.READY, f"changing lane {side}"),
        ("occupied", {f"{side}_occupied": True, f"{side}_indicator": True}, Phase.BLOCKED, "occupied"),
        ("other side occupied", {f"{other}_occupied": True}, Phase.WAIT_INDICATOR, f"tap {side} indicator"),
        ("solid line", {"no_lane_change": True, f"{side}_indicator": True}, Phase.BLOCKED, "no lane change here"),
      ):
        with self.subTest(side=side, name=name):
          plan = near(NavLaneChangePlanner(), **(base | kw))
          self.assertEqual((plan.phase, plan.proposal), (phase, "none" if phase == Phase.BLOCKED else side))
          self.assertIn(text, plan.advisory)
          self.assertEqual(plan.chime, phase == Phase.WAIT_INDICATOR)

  def test_minimum_speed_matches_desire_helper(self):
    self.assertEqual(near(NavLaneChangePlanner(), v_ego=8.8, distance_m=120.0).proposal, "none")
    self.assertEqual(near(NavLaneChangePlanner(), v_ego=9.0, distance_m=120.0).proposal, "right")

  def test_planning_starts_in_time_for_every_change(self):
    self.assertEqual(planning_horizon_m(0.0, 3), 150.0)
    self.assertEqual(planning_horizon_m(50.0, 6), 2000.0)
    horizon = planning_horizon_m(V120, 3)
    self.assertGreater(horizon, commit_distance_m(V120) + 3 * 10.0 * V120)  # at least 10 s for each of three lanes
    horizon = planning_horizon_m(V120, 4)  # the lane count is unknown here, so allow for four
    self.assertEqual(near(NavLaneChangePlanner(), distance_m=horizon + 10.0).proposal, "none")
    self.assertEqual(near(NavLaneChangePlanner(), distance_m=horizon - 10.0).proposal, "right")
    self.assertTrue(near(NavLaneChangePlanner(), distance_m=horizon + 10.0).hold_other_changes)  # no overtake just before

  def test_never_starts_inside_the_commit_zone(self):
    commit = commit_distance_m(V120)
    self.assertAlmostEqual(commit, 100.0)
    self.assertEqual(near(NavLaneChangePlanner(), distance_m=commit + 1.0, right_indicator=True).proposal, "right")
    for kind, modifier, text in (("off ramp", "right", "Exit missed"), ("turn", "right", "Turn missed")):
      plan = near(NavLaneChangePlanner(), distance_m=commit - 1.0, right_indicator=True, maneuver_type=kind, modifier=modifier)
      self.assertEqual((plan.proposal, plan.desire, plan.missed, plan.chime, plan.a_approach), ("none", "none", True, True, float("inf")))
      self.assertIn(text, plan.advisory)
    fork = near(NavLaneChangePlanner(), distance_m=commit - 1.0, maneuver_type="fork", modifier="slight right")
    self.assertEqual((fork.proposal, fork.missed), ("none", False))  # which lane splits is unknown, so nothing was missed for sure

  def test_missed_stays_missed_until_the_next_maneuver(self):
    p = NavLaneChangePlanner()
    self.assertTrue(near(p, 0.0, distance_m=90.0).chime)
    plan = near(p, 0.05, distance_m=88.0, lane_right=True, right_indicator=True)
    self.assertEqual((plan.missed, plan.chime), (True, False))
    self.assertTrue(near(p, 0.1, distance_m=150.0).missed)   # GPS noise, still the same exit
    self.assertFalse(near(p, 0.2, distance_m=1200.0).missed)
    self.assertTrue(near(p, 0.3, distance_m=90.0).missed)
    self.assertFalse(near(p, 0.4, maneuver_type="turn", distance_m=140.0).missed)
    self.assertTrue(near(p, 0.5, maneuver_type="turn", distance_m=90.0).missed)
    near(p, 0.6, maneuver_type="arrive")
    self.assertFalse(near(p, 0.7, maneuver_type="turn", distance_m=140.0).missed)

  def test_lost_distance_or_route_clears_the_plan(self):
    for kw in ({"distance_m": float("inf")}, {"distance_m": float("nan")}, {"maneuver_type": ""}):
      with self.subTest(kw):
        plan = near(NavLaneChangePlanner(), **kw)
        self.assertEqual((plan.kind, plan.phase, plan.proposal, plan.desire, plan.advisory), (Kind.NONE, Phase.IDLE, "none", "none", ""))

  def test_lane_must_be_seen_before_it_is_offered(self):
    p = NavLaneChangePlanner()
    self.assertEqual(hold(p, 0.0, 1.0, lane_right=False).proposal, "none")
    self.assertEqual(hold(p, 1.05, 0.15).proposal, "none")
    self.assertEqual(hold(p, 1.25, 0.2).proposal, "right")
    self.assertEqual(hold(p, 1.5, 0.8, lane_right=False).proposal, "right")  # a short dropout
    self.assertEqual(hold(p, 2.35, 0.6, lane_right=False).proposal, "none")
    self.assertEqual(hold(p, 3.0, 0.15).proposal, "none")
    near(p, 3.2, lane_right=False)
    self.assertEqual(near(p, 3.25).proposal, "none")  # one wrong frame delays the offer, but does not restart the count
    self.assertEqual(hold(p, 3.3, 0.15).proposal, "right")


class TestReminders(unittest.TestCase):
  def chimes(self, planner, seconds, distance, **kw):
    """Times at which the driver is reminded while driving towards the exit."""
    times = []
    for i in range(round(seconds / 0.05)):
      if near(planner, i * 0.05, distance_m=distance(i * 0.05), **kw).chime:
        times.append(i * 0.05)
    return times

  def test_reminders_are_spaced(self):
    times = self.chimes(NavLaneChangePlanner(), 60.0, lambda t: 1200.0)
    self.assertEqual(len(times), 3)
    self.assertEqual([round(b - a) for a, b in itertools.pairwise(times)], [8, 8])

  def test_one_urgent_reminder_when_time_runs_out(self):
    one_lane = {"lanes": (Lane(False), Lane(True))}
    times = self.chimes(NavLaneChangePlanner(), 14.0, lambda t: 499.0 - V120 * t, **one_lane)
    self.assertEqual([round(t) for t in times], [0, 5, 12])  # first, 7 s before the last chance, and "missed"
    times = self.chimes(NavLaneChangePlanner(), 34.0, lambda t: 1200.0 - V120 * t)
    self.assertEqual([round(t) for t in times], [0, 5, 13, 21, 33])  # maybe four lanes to go, so the urgent one comes earlier

  def test_wording_gets_urgent(self):
    self.assertTrue(near(NavLaneChangePlanner(), distance_m=1200.0).advisory.endswith("tap right indicator"))
    self.assertTrue(near(NavLaneChangePlanner(), distance_m=300.0).advisory.endswith("tap right indicator now"))

  def test_steering_over_without_the_indicator(self):
    times = self.chimes(NavLaneChangePlanner(), 7.0, lambda t: 1200.0, driver_steer="right")
    self.assertEqual([round(t) for t in times], [0, 3, 6])
    plan = near(NavLaneChangePlanner(), driver_steer="right")
    self.assertEqual(plan.advisory, "Indicator off: tap right indicator")
    self.assertNotIn("Indicator off", near(NavLaneChangePlanner(), driver_steer="left").advisory)
    self.assertNotIn("Indicator off", near(NavLaneChangePlanner(), driver_steer="right", right_indicator=True).advisory)

  def test_final_signal_is_asked_for_twice(self):
    p, times = NavLaneChangePlanner(), []
    for i in range(260):  # already in the exit lane, 400 m to go
      d = 400.0 - V120 * i * 0.05
      if d <= 0.0:
        break
      plan = near(p, i * 0.05, distance_m=d, lane_right=False)
      if plan.chime:
        times.append(d)
        self.assertIn("tap right indicator", plan.advisory)
      self.assertEqual(plan.desire, "none")
    self.assertEqual(len(times), 2)
    self.assertTrue(335.0 < times[0] <= 345.0 and 165.0 < times[1] <= 173.0, times)  # in time to slow down for the ramp, and at half of that

  def test_final_signal_is_not_asked_of_a_driver_going_elsewhere(self):
    plan = near(NavLaneChangePlanner(), distance_m=120.0, lane_right=False, left_indicator=True)
    self.assertEqual((plan.chime, plan.desire), (False, "none"))
    self.assertNotIn("tap", plan.advisory)


class TestLaneChangeTracking(unittest.TestCase):
  def change(self, planner, t, side="right", **kw):
    """One 4 s lane change. The road looks the same afterwards."""
    plan = hold(planner, t, 4.0, lane_change_active=True, **{f"{side}_indicator": True}, **kw)
    self.assertEqual((plan.phase, plan.proposal, plan.desire), (Phase.CHANGING, "none", "none"))
    return t + 4.05

  def test_changes_are_spaced(self):
    p = NavLaneChangePlanner()
    near(p, 0.0)
    t = self.change(p, 0.05)
    plan = hold(p, t, 2.8, right_indicator=True)
    self.assertEqual((plan.phase, plan.proposal), (Phase.SETTLING, "none"))
    plan = near(p, t + 3.1)
    self.assertEqual((plan.phase, plan.proposal, plan.chime), (Phase.WAIT_INDICATOR, "right", True))  # asks afresh for the next lane

  def test_a_fork_asks_for_one_lane_only(self):
    fork: dict[str, Any] = {"maneuver_type": "fork", "modifier": "slight right", "distance_m": 450.0}
    p = NavLaneChangePlanner()
    self.assertEqual(near(p, 0.0, **fork).proposal, "right")
    t = self.change(p, 0.05, **fork)
    self.assertEqual(hold(p, t, 5.0, **fork).proposal, "none")

  def test_the_next_fork_starts_counting_again(self):
    fork: dict[str, Any] = {"maneuver_type": "fork", "modifier": "slight right"}
    p = NavLaneChangePlanner()
    near(p, 0.0, distance_m=200.0, **fork)
    t = self.change(p, 0.05, distance_m=200.0, **fork)
    self.assertEqual(hold(p, t, 5.0, distance_m=150.0, **fork).proposal, "none")
    self.assertEqual(near(p, t + 5.1, distance_m=450.0, **fork).proposal, "right")

  def test_an_aborted_change_is_tried_again(self):
    fork: dict[str, Any] = {"maneuver_type": "fork", "modifier": "slight right", "distance_m": 450.0}
    p = NavLaneChangePlanner()
    near(p, 0.0, **fork)
    hold(p, 0.05, 1.0, lane_change_active=True, right_indicator=True, **fork)
    near(p, 1.1, lane_change_active=True, right_indicator=True, right_occupied=True, **fork)  # a car turned up, desire_helper goes back
    self.assertEqual(hold(p, 1.15, 5.0, **fork).proposal, "right")

  def test_traffic_on_the_other_side_is_not_an_abort(self):
    fork: dict[str, Any] = {"maneuver_type": "fork", "modifier": "slight right", "distance_m": 450.0}
    p = NavLaneChangePlanner()
    near(p, 0.0, **fork)
    t = self.change(p, 0.05, left_occupied=True, **fork)
    self.assertEqual(hold(p, t, 5.0, **fork).proposal, "none")

  def test_lane_guidance_counts_lanes(self):
    """
    Four lanes, the third serves the route. From the left edge that is two changes, and not a third.
    The model sees the next lane's neighbors halfway through a change, which used to make the planner lose count.
    """
    lanes = (Lane(False), Lane(False), Lane(True), Lane(False))
    p, t = NavLaneChangePlanner(), 0.0
    for step in range(2):
      plan = hold(p, t, 3.2, lanes=lanes, lane_left=step > 0, distance_m=450.0)
      self.assertEqual(plan.proposal, "right", step)
      t = self.change(p, t + 3.25, lanes=lanes, lane_left=True, distance_m=450.0)
    plan = hold(p, t, 5.0, lanes=lanes, lane_left=True, distance_m=450.0)
    self.assertEqual((plan.proposal, plan.phase), ("none", Phase.IN_POSITION))

  def test_lane_guidance_goes_to_the_nearest_active_lane(self):
    for lanes, left, right, expected in (
      ((True, False, False), True, False, "left"),
      ((True, False, True), True, False, "none"),
      ((False, True, True), False, True, "right"),
      ((True,), False, False, "none"),
    ):
      with self.subTest(lanes=lanes):
        plan = near(NavLaneChangePlanner(), lanes=tuple(Lane(a) for a in lanes), lane_left=left, lane_right=right, distance_m=450.0)
        self.assertEqual(plan.proposal, expected)

  def test_unknown_lane(self):
    """Lanes on both sides, so the index is unknown: an exit still says which way, going straight does not."""
    lanes = (Lane(False), Lane(True), Lane(True), Lane(True))
    self.assertEqual(near(NavLaneChangePlanner(), lanes=lanes, distance_m=450.0, lane_left=True).proposal, "right")
    through = near(NavLaneChangePlanner(), lanes=lanes, distance_m=450.0, lane_left=True, maneuver_type="continue", modifier="straight")
    self.assertEqual((through.proposal, through.phase), ("none", Phase.IDLE))

  def test_guidance_for_going_straight(self):
    """The leftmost lane turns off here, so move right to stay on the road."""
    lanes = (Lane(False), Lane(True), Lane(True))
    plan = near(NavLaneChangePlanner(), lanes=lanes, maneuver_type="continue", modifier="straight", distance_m=500.0)
    self.assertEqual(plan.proposal, "right")
    self.assertIn("Continue straight", plan.advisory)
    self.assertEqual(near(NavLaneChangePlanner(), maneuver_type="continue", modifier="straight").kind, Kind.NONE)  # no guidance, nothing to plan

  def test_a_new_road_layout_forgets_the_lane(self):
    p = NavLaneChangePlanner()
    near(p, 0.0, lanes=(Lane(False), Lane(True)), maneuver_type="continue", modifier="straight")
    plan = near(p, 0.05, lanes=(Lane(True), Lane(False), Lane(False)), lane_left=True, maneuver_type="continue", modifier="straight")
    self.assertEqual(plan.proposal, "none")


class TestApproach(unittest.TestCase):
  def slow_down(self, v, distance, **kw):
    """Drive at the maneuver following a_approach. Returns the speed there and the hardest braking."""
    p, t, hardest, first = NavLaneChangePlanner(), 0.0, 0.0, None
    while distance > 0.0 and t < 120.0:
      plan = near(p, t, v_ego=v, distance_m=distance, lane_right=False, **kw)
      a = min(0.0, plan.a_approach)
      if a < 0.0 and first is None:
        first = distance
      hardest = min(hardest, a)
      v = max(0.0, v + a * 0.05)
      distance -= v * 0.05
      t += 0.05
    return v * 3.6, hardest, first

  def test_turn_and_ramp_speeds(self):
    v, hardest, first = self.slow_down(70.0 / 3.6, 400.0, maneuver_type="turn")
    self.assertTrue(28.0 < v < 36.0, v)
    self.assertGreaterEqual(hardest, -APPROACH_DECEL_MAX)
    self.assertTrue(100.0 < first < 150.0, first)  # late enough not to hold up traffic
    v, hardest, _ = self.slow_down(V120, 800.0, right_indicator=True)
    self.assertTrue(58.0 < v < 68.0, v)
    self.assertGreaterEqual(hardest, -APPROACH_DECEL_MAX)

  def test_the_main_carriageway_is_never_slowed_on_a_guess(self):
    for kw in ({}, {"left_indicator": True}, {"left_indicator": True, "right_indicator": True}):
      self.assertEqual(self.slow_down(V120, 800.0, **kw)[1], 0.0)

  def test_cancelling_the_signal_releases_the_brakes(self):
    p = NavLaneChangePlanner()
    self.assertLess(near(p, 0.0, distance_m=250.0, lane_right=False, right_indicator=True).a_approach, -1.0)
    self.assertEqual(near(p, 0.1, distance_m=247.0, lane_right=False).a_approach, float("inf"))

  def test_forks_and_merges_do_not_slow_the_car(self):
    for kind in ("fork", "merge"):
      self.assertEqual(self.slow_down(V120, 500.0, maneuver_type=kind, right_indicator=True)[1], 0.0)

  def test_desire_only_when_signaled_close_and_slow_enough(self):
    for kind, side, kw, expected in (
      ("off ramp", "right", {"distance_m": 125.0}, "keepRight"), ("off ramp", "left", {"distance_m": 125.0}, "keepLeft"),
      ("off ramp", "right", {"distance_m": 200.0}, "none"), ("fork", "slight left", {"distance_m": 125.0}, "keepLeft"),
      ("merge", "slight left", {"distance_m": 125.0}, "keepLeft"), ("merge", "slight right", {"distance_m": 125.0}, "keepRight"),
      ("turn", "left", {"distance_m": 30.0, "v_ego": 10.0}, "turnLeft"), ("turn", "right", {"distance_m": 30.0, "v_ego": 10.0}, "turnRight"),
      ("turn", "right", {"distance_m": 30.0, "v_ego": 15.0}, "none"),  # too fast to turn
      ("turn", "right", {"distance_m": 80.0, "v_ego": 10.0}, "none"),
    ):
      with self.subTest(kind=kind, side=side, **kw):
        lit = "left" if "left" in side else "right"
        args = {"maneuver_type": kind, "modifier": side, "lane_right": False} | kw
        self.assertEqual(near(NavLaneChangePlanner(), **args, **{f"{lit}_indicator": True}).desire, expected)
        self.assertEqual(near(NavLaneChangePlanner(), **args).desire, "none")
        self.assertEqual(near(NavLaneChangePlanner(), **args, left_indicator=True, right_indicator=True).desire, "none")

  def test_labels(self):
    for kind, modifier, text in (("off ramp", "right", "Exit right in 300 m"), ("fork", "slight left", "Keep left in 300 m"),
                                 ("merge", "slight right", "Merge right in 300 m"), ("turn", "left", "Turn left in 300 m")):
      plan = near(NavLaneChangePlanner(), maneuver_type=kind, modifier=modifier, distance_m=320.0, v_ego=25.0, lane_right=False)
      self.assertEqual(plan.advisory, text)


class TestPlannerIntegration(unittest.TestCase):
  def overtake(self, p, t, **kw):
    base: dict[str, Any] = {"t_s": t, "v_ego": 30.0, "slower_lead": True, "lead_present": True, "lead_d_rel": 80.0, "lead_v": 25.0, "lane_to_left": True}
    return p.update(FSDInputs(**(base | kw))).proposed_lane_change

  def test_indicator_left_on_does_not_chain_overtakes(self):
    p = FSDPlanner()
    self.assertEqual(self.overtake(p, 0.0, left_blinker=True), "left")
    for i in range(1, 80):
      self.overtake(p, i * 0.05, left_blinker=True, lane_change_active=True)
    offers = [t for t in (4.0 + i * 0.05 for i in range(100)) if self.overtake(p, t, left_blinker=True) == "left"]
    self.assertAlmostEqual(offers[0], 6.95, delta=0.06)

  def test_a_flicker_of_a_lane_is_no_overtaking_lane(self):
    p = FSDPlanner()
    self.assertEqual(self.overtake(p, 0.0, lane_to_left=False), "none")
    for i in range(1, 100):
      self.assertEqual(self.overtake(p, i * 0.05, lane_to_left=i % 10 < 3), "none")
    offers = [self.overtake(p, 5.0 + i * 0.05) for i in range(30)]
    self.assertIn(offers.index("left"), (19, 20, 21))
    self.assertEqual(self.overtake(p, 7.0, lane_to_left=False), "none")

  def test_a_shoulder_is_no_overtaking_lane(self):
    self.assertEqual(self.overtake(FSDPlanner(), 0.0, nav_lane_left_ok=False), "none")

  def test_far_maneuver_leaves_the_car_alone(self):
    for mtype, desire in (("off ramp", "turnRight"), ("fork", "keepLeft"), ("roundabout", "turnLeft")):
      out = FSDPlanner().update(FSDInputs(v_ego=V120, nav_desire=desire, nav_maneuver_type=mtype, nav_maneuver_m=5000.0, posted_limit_kph=120.0))
      self.assertEqual((out.desire, out.a_target), ("none", float("inf")))

  def test_passing_an_exit_unsignaled_does_not_brake(self):
    p = FSDPlanner()
    for d in range(600, 0, -2):
      out = p.update(FSDInputs(v_ego=V120, nav_desire="turnRight", nav_maneuver_type="off ramp", nav_maneuver_m=float(d), posted_limit_kph=120.0))
      self.assertEqual(out.a_target, float("inf"))
      self.assertEqual(out.desire, "none")

  def test_emergency_vehicle_beats_the_route(self):
    out = FSDPlanner().update(FSDInputs(
      v_ego=25.0, emergency_vehicle=True, lane_to_right=True, lane_to_left=True,
      nav_desire="turnLeft", nav_maneuver_type="off ramp", nav_modifier="left", nav_maneuver_m=600.0))
    self.assertEqual(out.proposed_lane_change, "right")

  def test_toll_gantry_holds_the_lane(self):
    out = FSDPlanner().update(FSDInputs(v_ego=25.0, toll_gantry=True, lane_to_right=True, right_blinker=True,
                                        nav_desire="turnRight", nav_maneuver_type="off ramp", nav_maneuver_m=600.0))
    self.assertEqual((out.proposed_lane_change, out.auto_lane_change), ("none", "none"))


def exit_inputs(side="right", **kw):
  base: dict[str, Any] = {"v_ego": 25.0, "nav_desire": "turnRight" if side == "right" else "turnLeft", "nav_maneuver_type": "off ramp", "nav_modifier": side,
                          "nav_maneuver_m": 600.0, "lane_to_left": True, "lane_to_right": True}
  return FSDInputs(**(base | kw))


class TestOverlay(unittest.TestCase):
  def test_every_sensor_can_block_its_side(self):
    for side, other in (("left", "right"), ("right", "left")):
      for sensor in ("{}_blindspot", "side_cam_{}_threat", "das_side_{}"):
        with self.subTest(side=side, sensor=sensor):
          out = FSDPlanner().update(exit_inputs(side, **{sensor.format(side): True, f"{side}_blinker": True}))
          self.assertEqual((out.proposed_lane_change, out.auto_lane_change), ("none", "none"))
          self.assertIn("occupied", out.advisory)
          self.assertEqual(FSDPlanner().update(exit_inputs(side, **{sensor.format(other): True})).proposed_lane_change, side)

  def test_a_shoulder_is_not_offered(self):
    for side in ("left", "right"):
      self.assertEqual(FSDPlanner().update(exit_inputs(side, **{f"nav_lane_{side}_ok": False})).proposed_lane_change, "none")
      self.assertEqual(FSDPlanner().update(exit_inputs(side, **{f"lane_to_{side}": False})).proposed_lane_change, "none")

  def test_mapped_no_change_zone(self):
    out = FSDPlanner().update(exit_inputs(no_lane_change_zone=True, right_blinker=True))
    self.assertEqual((out.proposed_lane_change, out.auto_lane_change), ("none", "none"))
    self.assertIn("no lane change here", out.advisory)

  def test_blinker_or_stalk_starts_it_but_not_hazards(self):
    for side, other in (("left", "right"), ("right", "left")):
      for signal in ("{}_blinker", "stalk_{}"):
        out = FSDPlanner().update(exit_inputs(side, **{signal.format(side): True}))
        self.assertEqual((out.auto_lane_change, out.nav_phase), (side, "ready"))
        out = FSDPlanner().update(exit_inputs(side, **{signal.format(side): True, signal.format(other): True}))
        self.assertEqual(out.auto_lane_change, "none")

  def test_switches(self):
    p = FSDPlanner()
    p.enable_nav = False
    out = p.update(exit_inputs(nav_lanes=(Lane(False), Lane(True)), map_lane_desire="keepRight"))
    self.assertEqual((out.proposed_lane_change, out.desire, out.advisory, out.nav_phase), ("none", "none", "", "idle"))
    p = FSDPlanner()
    p.enable_auto_lc = False
    out = p.update(exit_inputs(right_blinker=True))
    self.assertEqual((out.proposed_lane_change, out.auto_lane_change), ("none", "none"))

  def test_lane_guidance_alone_is_a_route(self):
    out = FSDPlanner().update(exit_inputs(nav_desire="none", nav_maneuver_type="continue", nav_modifier="straight", lane_to_left=False,
                                          nav_lanes=(Lane(False), Lane(True), Lane(True)), nav_maneuver_m=300.0))
    self.assertEqual(out.proposed_lane_change, "right")

  def test_braking_for_a_turn_reaches_the_target(self):
    p = FSDPlanner()
    requests = [0.0]
    for _ in range(20):
      out = p.update(exit_inputs(nav_maneuver_type="turn", nav_maneuver_m=100.0, v_ego=18.0, lane_to_right=False, posted_limit_kph=80.0))
      self.assertIn("nav_approach", out.reasons)
      requests.append(out.a_target)
    self.assertTrue(-APPROACH_DECEL_MAX <= requests[-1] < -1.0, requests[-1])
    steps = [a - b for a, b in itertools.pairwise(requests)]
    self.assertLessEqual(max(steps), COMFORT_JERK * PLANNER_DT_S + 1e-6, "route braking must build up smoothly")

  def test_a_hazard_before_a_turn_gets_the_same_braking_as_without_a_route(self):
    hazards: list[dict[str, Any]] = [{"debris_in_path": True}, {"cone_in_path": True}, {"pedestrian_in_path": True}, {"animal_in_path": True}]
    for hazard in hazards + [h | {"lead_present": True, "lead_d_rel": 20.0, "lead_v": 0.0} for h in hazards]:
      with self.subTest(hazard=hazard):
        turn, straight = FSDPlanner(), FSDPlanner()
        on_route = {"nav_maneuver_type": "turn", "nav_maneuver_m": 100.0}
        no_route = {"nav_maneuver_type": "", "nav_modifier": "", "nav_desire": "none", "nav_maneuver_m": float("inf")}
        for i in range(30):
          kw = hazard if i >= 3 else {}
          a, b = (p.update(exit_inputs(v_ego=18.0, posted_limit_kph=80.0, **route, **kw)).a_target for p, route in ((turn, on_route), (straight, no_route)))
          if i >= 3:
            self.assertLessEqual(a, b + 1e-6)

  def test_reminders_run_without_a_clock(self):
    """t_s is nan when the log time is missing. The planner then counts 20 Hz frames."""
    p = FSDPlanner()
    self.assertEqual(sum(p.update(exit_inputs(v_ego=V120, nav_maneuver_m=1200.0)).lane_change_chime for _ in range(20 * 15)), 2)
    p, clock = FSDPlanner(), 0
    for i in range(20 * 15):
      clock += p.update(exit_inputs(v_ego=V120, nav_maneuver_m=1200.0, t_s=500.0 + i * 0.1)).lane_change_chime
    self.assertEqual(clock, 3)  # 30 s by the log clock

  def test_losing_the_route_starts_afresh(self):
    p = FSDPlanner()
    self.assertEqual(p.update(exit_inputs(nav_maneuver_m=50.0)).nav_phase, "missed")
    p.update(exit_inputs(nav_desire="none", nav_maneuver_type="", nav_maneuver_m=float("inf")))
    self.assertNotEqual(p.update(exit_inputs(nav_maneuver_m=120.0)).nav_phase, "missed")

  def test_overtakes_stop_before_the_route_needs_the_lane(self):
    slow: dict[str, Any] = {"slower_lead": True, "lead_present": True, "lead_d_rel": 80.0, "lead_v": 20.0, "lane_to_right": False, "v_ego": V120}
    self.assertEqual(FSDPlanner().update(exit_inputs(nav_maneuver_m=9000.0, **slow)).proposed_lane_change, "left")
    self.assertEqual(FSDPlanner().update(exit_inputs(nav_maneuver_m=1500.0, **slow)).proposed_lane_change, "none")

  def test_overtakes_respect_the_switch_and_solid_lines(self):
    slow: dict[str, Any] = {"v_ego": V120, "slower_lead": True, "lead_present": True, "lead_d_rel": 80.0, "lead_v": 20.0, "lane_to_left": True}
    p = FSDPlanner()
    self.assertEqual(p.update(FSDInputs(**slow)).proposed_lane_change, "left")
    self.assertEqual(p.update(FSDInputs(**slow, no_lane_change_zone=True)).proposed_lane_change, "none")
    p.enable_auto_lc = False
    self.assertEqual(p.update(FSDInputs(**slow)).proposed_lane_change, "none")

  def test_signaled_exit_reaches_the_model(self):
    for signal, desire in (({"right_blinker": True}, "keepRight"), ({}, "none")):
      self.assertEqual(FSDPlanner().update(exit_inputs(nav_maneuver_m=90.0, lane_to_right=False, **signal)).desire, desire)

  def test_a_missed_turn_is_not_taken_anyway(self):
    turn: dict[str, Any] = {"nav_maneuver_type": "turn", "nav_maneuver_m": 30.0, "unprotected_turn": True, "v_ego": 10.0, "right_blinker": True}
    missed = FSDPlanner().update(exit_inputs(**turn))
    self.assertEqual((missed.nav_phase, missed.creep, missed.desire), ("missed", False, "none"))
    taken = FSDPlanner().update(exit_inputs(**turn, lane_to_right=False))
    self.assertEqual((taken.creep, taken.desire), (True, "turnRight"))

  def test_toll_gantry_only_matters_with_its_switch(self):
    for on, proposal in ((True, "none"), (False, "right")):
      p = FSDPlanner()
      p.enable_toll = on
      self.assertEqual(p.update(exit_inputs(toll_gantry=True)).proposed_lane_change, proposal)

  def test_u_turn_needs_the_left_indicator(self):
    turn: dict[str, Any] = {"nav_maneuver_type": "uturn", "u_turn": True, "nav_maneuver_m": 30.0, "v_ego": 5.0, "lane_to_left": False}
    for signal, desire in (({}, "none"), ({"left_blinker": True}, "turnLeft"), ({"stalk_left": True}, "turnLeft"), ({"right_blinker": True}, "none"),
                           ({"left_blinker": True, "right_blinker": True}, "none"), ({"stalk_left": True, "stalk_right": True}, "none")):
      with self.subTest(signal):
        out = FSDPlanner().update(exit_inputs("left", **turn, **signal))
        self.assertEqual((out.desire, out.advisory), (desire, "U-turn"))

  def test_map_hints_follow_the_same_lane_rules(self):
    """A closure reported by map fusion, without a route."""
    for side, other in (("left", "right"), ("right", "left")):
      hint: dict[str, Any] = {"nav_desire": "none", "nav_maneuver_type": "", "map_lane_desire": f"keep{side.title()}", "nav_maneuver_m": 150.0}
      self.assertEqual(FSDPlanner().update(exit_inputs(side, **hint)).proposed_lane_change, side)
      self.assertEqual(FSDPlanner().update(exit_inputs(side, **hint)).auto_lane_change, "none")
      self.assertEqual(FSDPlanner().update(exit_inputs(side, **hint, **{f"{other}_blindspot": True})).proposed_lane_change, side)
      for block in ({"nav_maneuver_m": 200.0}, {f"lane_to_{side}": False}, {f"{side}_blindspot": True}, {"no_lane_change_zone": True}):
        with self.subTest(side=side, **block):
          self.assertEqual(FSDPlanner().update(exit_inputs(side, **(hint | block))).proposed_lane_change, "none")


class TestClosedLoop(unittest.TestCase):
  def test_scenarios(self):
    for sc in SCENARIOS:
      with self.subTest(sc.name):
        self.assertEqual(check(sc, run(sc)), [])

  def test_random_drives_keep_the_rules(self):
    rows = run_random(150, seed=99)
    self.assertEqual([(sc, r.violations) for sc, r in rows if r.violations], [])
    self.assertGreater(sum(r.changes for _, r in rows), 50)


class TestOfflineRoute(unittest.TestCase):
  def test_exit_is_announced_along_the_whole_approach(self):
    router, plan = plan_route()
    last = float("inf")
    for i in range(30):
      inst = router.instruction_at(plan, 25.0, 55.0 + 0.001 * i)
      self.assertEqual((inst["maneuverType"], inst["maneuverModifier"]), ("off ramp", "right"))
      self.assertLess(inst["maneuverDistance"], last)
      last = inst["maneuverDistance"]
    self.assertAlmostEqual(last, 100.8, delta=1.0)
    self.assertEqual(router.instruction_at(plan, 24.997, 55.033)["maneuverType"], "arrive")

  def test_remaining_distance_and_time_count_down(self):
    router, plan = plan_route()
    total = sum(s.distance_m for s in plan.steps)
    start, half = router.instruction_at(plan, 25.0, 55.0), router.instruction_at(plan, 25.0, 55.005)
    self.assertAlmostEqual(start["distanceRemaining"], total, delta=1.0)
    self.assertAlmostEqual(start["timeRemaining"], total / 30.0, delta=0.1)
    self.assertAlmostEqual(half["distanceRemaining"], total - plan.steps[0].distance_m / 2.0, delta=5.0)
    self.assertAlmostEqual(half["timeRemaining"], half["distanceRemaining"] / 30.0, delta=0.2)

  def test_beside_before_and_beyond_the_route(self):
    router, plan = plan_route()
    beside = router.instruction_at(plan, 25.0003, 55.015)  # 33 m off the road
    self.assertEqual((beside["stepIndex"], beside["maneuverType"]), (1, "off ramp"))
    before = router.instruction_at(plan, 25.0, 54.995)
    self.assertAlmostEqual(before["maneuverDistance"], sum(s.distance_m for s in plan.steps[:3]), delta=1.0)
    beyond = router.instruction_at(plan, 24.994, 55.0355)
    self.assertEqual(beyond["maneuverType"], "arrive")
    self.assertAlmostEqual(beyond["distanceRemaining"], 0.0, delta=1.0)
    self.assertFalse(router.instruction_at(RoutePlan(), 25.0, 55.0)["valid"])

  def test_repeated_points_do_not_divide_by_zero(self):
    router, plan = plan_route()
    doubled = RoutePlan(steps=[plan.steps[0], RouteStep("a", 25.0, 55.0, 0.0, 0.0, "continue", "straight", ""), *plan.steps[1:]], geometry=plan.geometry)
    inst = router.instruction_at(doubled, 25.0, 55.0)
    self.assertEqual(inst["maneuverType"], "off ramp")

  def test_what_counts_as_a_maneuver(self):
    for kind, modifier, expected in (("continue", "straight", False), ("new name", "", False), ("", "", False), ("continue", "left", True),
                                     ("turn", "straight", True), ("fork", "", True), ("arrive", "", True), ("arrive", "straight", True)):
      with self.subTest(kind=kind, modifier=modifier):
        self.assertEqual(is_maneuver(RouteStep("x", 0.0, 0.0, 1.0, 1.0, kind, modifier, "")), expected)

  def test_legs_end_at_maneuvers(self):
    _, plan = plan_route()
    self.assertEqual([("".join(s.node_id for s in leg), m.maneuver_type) for leg, m in maneuver_legs(plan)], [("abc", "off ramp"), ("d", "arrive")])


class TestNavd(unittest.TestCase):
  def test_offline_banner_is_the_upcoming_maneuver(self):
    router, plan = plan_route()
    router.route = lambda *_: plan
    pm = MagicMock()
    engine = RouteEngine(MagicMock(), pm, params=MagicMock(get=MagicMock(return_value=None)))
    with patch("openpilot.selfdrive.heliora.offline_nav.UAEOfflineRouter", return_value=router):
      engine.last_position = (55.005, 25.0)
      self.assertTrue(engine._apply_offline_route((55.035, 24.995)))
    engine.send_instruction()
    inst = pm.send.call_args.args[1].navInstruction
    self.assertEqual((inst.maneuverType, inst.maneuverModifier), ("off ramp", "right"))
    self.assertAlmostEqual(inst.maneuverDistance, 2520.0, delta=10.0)

  def test_lane_guidance(self):
    inst = messaging.new_message("navInstruction").navInstruction
    set_banner(inst, [{"distanceAlongGeometry": 100, "primary": {"text": "Exit"}, "sub": {"components": [
      {"type": "lane", "active": False, "directions": ["straight"]},
      {"type": "lane", "active": True, "directions": ["straight", "slight right"], "active_direction": "slight right"},
      {"type": "text", "text": "x"},
    ]}}], 50)
    self.assertEqual([(ln.active, [str(d) for d in ln.directions]) for ln in inst.lanes], [(False, ["straight"]), (True, ["straight", "slightRight"])])
    self.assertEqual(str(inst.lanes[1].activeDirection), "slightRight")

  def test_incomplete_lane_guidance(self):
    inst = messaging.new_message("navInstruction").navInstruction
    set_banner(inst, [{"distanceAlongGeometry": 100, "primary": {"text": "Exit"}, "sub": {"components": [
      {"type": "lane"}, {"type": "lane", "active": True, "directions": ["loop"], "active_direction": "loop"}]}}], 50)
    self.assertEqual([(ln.active, [str(d) for d in ln.directions]) for ln in inst.lanes], [(False, []), (True, ["none"])])
    set_banner(inst, [{"distanceAlongGeometry": 100, "primary": {"text": "Exit"}}], 50)
    self.assertEqual(len(inst.lanes), 0)  # guidance for the last maneuver must not linger


class FakeSM(dict):
  def __init__(self, nav_type, modifier, distance, **car):
    msgs = {s: messaging.new_message(s) for s in ("carState", "modelV2", "navInstruction", "radarState", "driverMonitoringState")}
    super().__init__({k: getattr(m, k) for k, m in msgs.items()})
    self.alive = dict.fromkeys(msgs, True)
    self.logMonoTime = {"carState": 2_000_000_000, "navInstruction": 1_500_000_000}
    cs = self["carState"]
    cs.vEgo, cs.gearShifter = 30.0, "drive"
    for k, v in car.items():
      setattr(cs, k, v)
    nav = self["navInstruction"]
    nav.maneuverType, nav.maneuverModifier, nav.maneuverDistance = nav_type, modifier, distance
    nav.lanes = [{"active": False, "directions": ["straight"]}, {"active": True, "directions": ["right"]}]
    mv = self["modelV2"]
    mv.laneLines = [{"y": [y]} for y in (-5.4, -1.8, 1.8, 5.4)]
    mv.laneLineProbs = [0.9] * 4
    mv.roadEdges = [{"y": [-9.0]}, {"y": [9.0]}]
    mv.roadEdgeStds = [0.2, 0.2]


class TestRuntime(unittest.TestCase):
  def inputs(self, *args, **car):
    rt = FSDRuntime(None)
    return rt.build_inputs(FakeSM(*args, **car))

  def test_real_messages_reach_the_planner(self):
    inp = self.inputs("off ramp", "right", 400.0, steeringPressed=True, steeringTorque=-2.0)
    self.assertAlmostEqual(inp.nav_maneuver_m, 385.0, delta=0.1)  # half a second old at 30 m/s
    self.assertEqual((inp.nav_modifier, len(inp.nav_lanes), inp.driver_steer), ("right", 2, "right"))
    self.assertTrue(inp.lane_to_right and inp.nav_lane_right_ok and inp.nav_lane_left_ok)
    self.assertFalse(inp.lane_change_active)
    out = FSDPlanner().update(inp)
    self.assertEqual((out.proposed_lane_change, out.auto_lane_change), ("right", "none"))
    self.assertEqual(out.advisory, "Indicator off: tap right indicator")  # already steering over

  def test_navigation_message_age(self):
    for age_ns, expected in ((0, 400.0), (1_000_000_000, 370.0), (60_000_000_000, 340.0), (-5_000_000_000, 400.0)):  # at most 2 s of travel
      with self.subTest(age_ns):
        sm = FakeSM("off ramp", "right", 400.0)
        sm.logMonoTime = {"carState": 70_000_000_000, "navInstruction": 70_000_000_000 - age_ns}
        self.assertAlmostEqual(FSDRuntime(None).build_inputs(sm).nav_maneuver_m, expected, delta=0.1)
    sm.logMonoTime = {}
    inp = FSDRuntime(None).build_inputs(sm)
    self.assertAlmostEqual(inp.nav_maneuver_m, 400.0, delta=0.1)
    self.assertNotEqual(inp.t_s, inp.t_s)  # nan, so the planner counts frames

  def test_route_ends_with_its_message(self):
    rt, sm = FSDRuntime(None), FakeSM("off ramp", "right", 400.0)
    self.assertEqual(len(rt.build_inputs(sm).nav_lanes), 2)
    sm.alive["navInstruction"] = False
    inp = rt.build_inputs(sm)
    self.assertEqual((inp.nav_desire, inp.nav_modifier, inp.nav_lanes, inp.nav_maneuver_m), ("none", "", (), float("inf")))

  def test_guidance_for_going_straight_is_passed_on(self):
    inp = self.inputs("continue", "straight", 400.0)
    self.assertEqual((inp.nav_desire, len(inp.nav_lanes)), ("none", 2))
    self.assertAlmostEqual(inp.nav_maneuver_m, 385.0, delta=0.1)

  def test_driver_steering_side(self):
    for pressed, torque, side in ((True, 2.0, "left"), (True, -2.0, "right"), (True, 0.0, "none"), (False, 2.0, "none")):
      with self.subTest(pressed=pressed, torque=torque):
        self.assertEqual(self.inputs("off ramp", "right", 400.0, steeringPressed=pressed, steeringTorque=torque).driver_steer, side)
    self.assertAlmostEqual(self.inputs("off ramp", "right", 400.0).t_s, 2.0)

  def test_running_lane_change_is_seen(self):
    sm = FakeSM("off ramp", "right", 400.0)
    for state, active in (("off", False), ("preLaneChange", False), ("laneChangeStarting", True)):
      sm["modelV2"].meta.laneChangeState = state
      self.assertEqual(FSDRuntime(None).build_inputs(sm).lane_change_active, active)

  def test_shoulder_on_either_side(self):
    for lines, left, right in (((-4.8, -1.8, 1.8, 5.4), False, True), ((-5.4, -1.8, 1.8, 4.8), True, False)):
      sm = FakeSM("off ramp", "right", 400.0)
      sm["modelV2"].laneLines = [{"y": [y]} for y in lines]
      sm["modelV2"].roadEdges = [{"y": [lines[0] - 0.1]}, {"y": [lines[3] + 0.1]}]
      inp = FSDRuntime(None).build_inputs(sm)
      self.assertEqual((inp.nav_lane_left_ok, inp.nav_lane_right_ok), (left, right))

  def test_missing_road_edges_do_not_hide_a_running_lane_change(self):
    for edges, stds in (([], []), ([{"y": []}, {"y": []}], [0.2, 0.2]), ([{"y": [-9.0]}, {"y": [9.0]}], [])):
      with self.subTest(edges=edges, stds=stds):
        sm = FakeSM("off ramp", "right", 400.0)
        mv = sm["modelV2"]
        mv.laneLines = [{"y": [y]} for y in (-5.4, -1.8, 1.8, 3.5)]  # 1.7 m on the right is no lane
        mv.roadEdges, mv.roadEdgeStds = edges, stds
        mv.meta.laneChangeState = "laneChangeStarting"
        inp = FSDRuntime(None).build_inputs(sm)
        self.assertEqual((inp.nav_lane_left_ok, inp.nav_lane_right_ok, inp.lane_change_active), (True, False, True))

  def test_tesla_navigation_replaces_the_message(self):
    store: dict[str, Any] = {"HelioraTeslaNav": True, "HelioraTeslaNavSeen": True, "HelioraTeslaNavActive": True, "HelioraTeslaNextBranchM": 300.0,
                             "HelioraTeslaNextLeft": True}
    rt = FSDRuntime(SimpleNamespace(get=lambda k, **_: store.get(k), put=store.__setitem__, put_bool=store.__setitem__))
    inp = rt.build_inputs(FakeSM("off ramp", "right", 400.0))
    self.assertEqual((inp.nav_desire, inp.nav_modifier, inp.nav_lanes, inp.nav_maneuver_m), ("turnLeft", "", (), 300.0))
    self.assertEqual(classify(inp.nav_maneuver_type, inp.nav_modifier, inp.nav_desire), (Kind.EXIT, "left"))

  def test_ramp_is_not_an_unprotected_turn(self):
    self.assertFalse(self.inputs("off ramp", "right", 40.0).unprotected_turn)
    self.assertTrue(self.inputs("turn", "left", 40.0).unprotected_turn)
    self.assertFalse(self.inputs("turn", "left", 80.0).unprotected_turn)
    self.assertFalse(self.inputs("turn", "straight", 40.0).unprotected_turn)

  def test_merge_only_counts_when_close(self):
    self.assertFalse(self.inputs("fork", "slight left", 9000.0).merge)
    self.assertTrue(self.inputs("merge", "slight left", 200.0).merge)
    self.assertTrue(self.inputs("on ramp", "slight left", 200.0).merge)
    self.assertFalse(self.inputs("turn", "left", 200.0).merge)

  def test_stale_advisory_is_cleared(self):
    store = {}
    params = SimpleNamespace(get=lambda k, **_: store.get(k, True if k in ("HelioraFSD", "HelioraFSDNav", "HelioraFSDAutoLaneChange") else None),
                             put=store.__setitem__, put_bool=store.__setitem__)
    rt = FSDRuntime(params)
    rt.update(FakeSM("off ramp", "right", 400.0))
    self.assertIn("Exit right", store["HelioraFSDAdvisory"])
    self.assertEqual(store["HelioraFSDAutoLaneChangeDir"], "right")
    rt.update(FakeSM("arrive", "", 800.0))
    self.assertEqual(store["HelioraFSDAdvisory"], "")


if __name__ == "__main__":
  unittest.main()
