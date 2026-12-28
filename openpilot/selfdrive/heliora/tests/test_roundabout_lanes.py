"""Roundabouts: which lane to enter in, and when to signal. All roads here are synthetic."""
import itertools
import math
import unittest
from typing import Any
from unittest.mock import MagicMock, patch

import numpy as np

from openpilot.selfdrive.heliora.nav_lane_change import Lane, NavLaneChangePlanner, NavLaneInputs, Phase, has_right_exit, roundabout_lane_goes, roundabout_lanes
from openpilot.selfdrive.heliora.offline_nav import UAEOfflineRouter, is_maneuver
from openpilot.selfdrive.navigation.navd import RouteEngine

THREE = (Lane(True, ("left", "straight")), Lane(True, ("straight",)), Lane(True, ("straight", "right")))
INTO_TWO = (*THREE[:2], Lane(False, ("right",)))
TWO = (Lane(True, ("left", "straight")), Lane(True, ("straight", "right")))
STRAIGHT_ONLY = Lane(True, ("straight",))  # right lane beside a separate right exit
M_PER_DEG = 111195.0
RADIUS_M = 30.0


def lonlat(points):
  return [(55.0 + x / (M_PER_DEG * math.cos(math.radians(25.0))), 25.0 + y / M_PER_DEG) for x, y in points]


def roundabout_route(exit_angle, degrees=None, exits=True, lanes=None):
  """Mapbox steps for a car coming from the south. exit_angle is measured along the circle: 90 is right, 180 straight, 270 left."""
  around = [math.radians(-90.0 + a) for a in range(0, exit_angle + 1, 10)]
  circle = [(RADIUS_M * math.cos(a), RADIUS_M * math.sin(a)) for a in around]
  ux, uy = math.cos(around[-1]), math.sin(around[-1])
  # The entry bends right just before the circle, and the exit bends after it
  roads = [[(0.0, -430.0), (0.0, -50.0), (4.0, -38.0), circle[0]], circle,
           [circle[-1], ((RADIUS_M + 10) * ux - 4 * uy, (RADIUS_M + 10) * uy + 4 * ux), (400.0 * ux, 400.0 * uy)]]
  # As documented, the modifier only describes the entry, which is to the right whichever exit is taken
  maneuvers = [("depart", ""), ("roundabout", "right"), ("exit roundabout", "right")]
  if not exits:
    roads, maneuvers = [roads[0], roads[1] + roads[2][1:]], maneuvers[:2]
  steps = []
  for road, (mtype, modifier) in zip(roads, maneuvers, strict=True):
    steps.append({"geometry": {"coordinates": lonlat(road)}, "distance": sum(math.dist(a, b) for a, b in itertools.pairwise(road)),
                  "duration": 20.0, "maneuver": {"type": mtype, "modifier": modifier}, "bannerInstructions": []})
  primary = {"text": "Enter the roundabout", "type": "roundabout", "modifier": "right"} | ({"degrees": degrees} if degrees is not None else {})
  steps[0]["bannerInstructions"] = [{"distanceAlongGeometry": 400.0, "primary": primary}]
  steps[1]["intersections"] = [{"lanes": lanes or []}]
  steps.append({"geometry": {"coordinates": [lonlat(roads[-1])[-1]] * 2}, "distance": 0.0, "duration": 0.0,
                "maneuver": {"type": "arrive"}, "bannerInstructions": []})
  return steps


def instruction(steps, step_idx, position):
  engine = RouteEngine(MagicMock(), MagicMock(), params=MagicMock(get=MagicMock(return_value=None)))
  engine.route, engine.step_idx = steps, step_idx
  engine.route_geometry = [np.array(s["geometry"]["coordinates"]) for s in steps]
  engine.last_position = lonlat([position])[0]
  engine.send_instruction()
  return engine.pm.send.call_args.args[1].navInstruction


class TestLaneRules(unittest.TestCase):
  def test_three_lanes(self):
    for side, expected in (("left", [0]), ("none", [0, 1, 2]), ("right", [2])):
      with self.subTest(side=side):
        self.assertEqual(roundabout_lanes(THREE, side), expected)

  def test_three_lanes_into_two(self):
    # The right lane may be ruled out by its marking or by the route guidance
    for right in (Lane(False, ("right",)), Lane(True, ("right",)), Lane(False)):
      with self.subTest(right=right):
        self.assertEqual(roundabout_lanes((*THREE[:2], right), "none"), [0, 1])
        self.assertEqual(roundabout_lanes((Lane(False), Lane(False), Lane(True, ("right",))), "right"), [2])

  def test_two_lanes(self):
    for side, expected in (("left", [0]), ("none", [0, 1]), ("right", [1])):
      with self.subTest(side=side):
        self.assertEqual(roundabout_lanes(TWO, side), expected)
    self.assertEqual(roundabout_lanes((TWO[0], Lane(True, ("right",))), "none"), [0])  # two lanes into one

  def test_separate_right_exit(self):
    self.assertFalse(has_right_exit(TWO) or has_right_exit(THREE) or has_right_exit(INTO_TWO) or has_right_exit(()))
    for lanes in ((TWO[0], STRAIGHT_ONLY), (*THREE[:2], STRAIGHT_ONLY)):
      with self.subTest(lanes=len(lanes)):
        self.assertTrue(has_right_exit(lanes))
        self.assertEqual(roundabout_lane_goes(lanes)[-1], "straight only")
        self.assertIn(len(lanes) - 1, roundabout_lanes(lanes, "none"))
        self.assertEqual(roundabout_lanes(lanes, "left"), [0])

  def test_road_markings_win_when_they_contradict_the_rule(self):
    self.assertEqual(roundabout_lanes((Lane(False), Lane(True, ("left",)), Lane(False)), "left"), [1])

  def test_other_lane_counts_follow_the_guidance(self):
    self.assertEqual(roundabout_lanes((Lane(True), Lane(False)), "none"), [0])
    self.assertEqual(roundabout_lanes((), "left"), [])


class TestApproach(unittest.TestCase):
  def plan(self, planner=None, **kw):
    lane = kw.pop("lane", 1)
    base: dict[str, Any] = {"t": 0.0, "v_ego": 14.0, "maneuver_type": "roundabout", "modifier": "straight", "distance_m": 180.0, "lanes": THREE,
            "lane_left": lane > 0, "lane_right": lane < 2}
    return (planner or NavLaneChangePlanner()).update(NavLaneInputs(**(base | kw)))

  def test_lane_is_chosen_before_the_roundabout(self):
    for modifier, lanes, wanted in (("left", THREE, ("none", "left", "left")), ("uturn", THREE, ("none", "left", "left")),
                                    ("right", THREE, ("right", "right", "none")), ("straight", THREE, ("none", "none", "none")),
                                    ("straight", INTO_TWO, ("none", "none", "left"))):
      for lane, side in enumerate(wanted):
        with self.subTest(modifier=modifier, right_lane=lanes[2].directions, lane=lane):
          self.assertEqual(self.plan(modifier=modifier, lanes=lanes, lane=lane).proposal, side)

  def test_too_late_to_leave_the_right_only_lane(self):
    plan = self.plan(lanes=INTO_TWO, lane=2, distance_m=30.0)
    self.assertEqual((plan.phase, plan.proposal, plan.desire), (Phase.MISSED, "none", "none"))
    self.assertEqual(plan.advisory, "Lane missed: this lane goes right only")
    self.assertLess(plan.a_approach, 0.0)  # it still has to slow for the circle

  def test_straight_on_is_not_signalled_at_the_entry(self):
    for kw in ({"left_indicator": True}, {"right_indicator": True}):
      planner = NavLaneChangePlanner()
      plans = [self.plan(planner, t=i * 0.05, distance_m=60.0 - i, **kw) for i in range(10)]
      self.assertTrue(all(p.advisory.endswith("indicator off") for p in plans))
      self.assertEqual(sum(p.chime for p in plans), 1)
    self.assertNotIn("indicator", self.plan(distance_m=60.0).advisory)

  def test_two_lane_approach(self):
    for modifier, wanted in (("left", ("none", "left")), ("right", ("right", "none")), ("straight", ("none", "none"))):
      for lane, side in enumerate(wanted):
        with self.subTest(modifier=modifier, lane=lane):
          plan = self.plan(modifier=modifier, lanes=TWO, lane_left=lane == 1, lane_right=lane == 0)
          self.assertEqual(plan.proposal, side)

  def test_right_turn_uses_the_separate_exit(self):
    kw = {"modifier": "right", "lanes": (TWO[0], STRAIGHT_ONLY), "v_ego": 8.0}
    self.assertEqual(self.plan(lane_left=False, lane_right=True, **(kw | {"v_ego": 14.0})).proposal, "right")
    asked = self.plan(lane_left=True, lane_right=False, distance_m=50.0, **kw)
    self.assertEqual((asked.desire, asked.advisory), ("none", "Right exit before the roundabout in 50 m: tap right indicator"))
    self.assertEqual(self.plan(lane_left=True, lane_right=False, distance_m=50.0, right_indicator=True, **kw).desire, "keepRight")

  def test_right_lane_without_guidance_warns(self):
    self.assertIn("check the right lane goes straight", self.plan(lanes=(), lane=2, distance_m=100.0).advisory)
    self.assertNotIn("check", self.plan(lanes=(), lane=1, distance_m=100.0).advisory)


class TestExitSignal(unittest.TestCase):
  ARC_M = 120.0

  def leave(self, modifier, entry=None, **kw):
    """Drive the arc after an entry towards `modifier`, and return (distance to the exit, plan) pairs."""
    planner, v = NavLaneChangePlanner(), 8.0
    planner.update(NavLaneInputs(v_ego=v, maneuver_type="roundabout", modifier=modifier, distance_m=5.0, **(entry or {})))
    return [(d, planner.update(NavLaneInputs(t=1.0 + (self.ARC_M - d) / v, v_ego=v, maneuver_type="exit roundabout", modifier="right",
                                             distance_m=float(d), **kw))) for d in range(int(self.ARC_M), -1, -1)]

  def test_signals_after_the_previous_exit(self):
    for modifier, last_arc in (("right", 100.0), ("straight", 60.0), ("left", 40.0), ("uturn", 30.0)):
      with self.subTest(modifier=modifier):
        asked = [d for d, p in self.leave(modifier) if p.advisory.endswith("tap right indicator")]
        self.assertAlmostEqual(asked[0], last_arc, delta=1.0)
        self.assertEqual(asked[-1], 0)

  def test_left_indicator_from_the_entry_has_to_change(self):
    rows = self.leave("left", left_indicator=True)
    self.assertTrue(any(p.chime for _, p in rows))
    self.assertTrue(rows[-1][1].advisory.endswith("tap right indicator"))
    self.assertEqual({p.desire for _, p in rows}, {"none"})

  def test_does_not_steer_out_at_an_earlier_exit(self):
    for d, p in self.leave("left", right_indicator=True):
      self.assertEqual(p.desire, "keepRight" if d <= 40 else "none")

  def test_wrong_lane_does_not_cut_across_to_the_exit(self):
    rows = self.leave("straight", entry={"lanes": INTO_TWO, "lane_left": True}, right_indicator=True)
    self.assertEqual({(p.desire, p.proposal) for _, p in rows}, {("none", "none")})

  def test_no_right_turn_from_the_circle_beside_a_right_exit(self):
    rows = self.leave("right", entry={"lanes": (TWO[0], STRAIGHT_ONLY), "lane_left": True}, right_indicator=True)
    self.assertEqual({(p.desire, p.proposal) for _, p in rows}, {("none", "none")})

  def test_never_changes_lane_in_the_circle(self):
    rows = self.leave("left", lane_left=True, lane_right=True)
    self.assertEqual({p.proposal for _, p in rows}, {"none"})
    self.assertTrue(all(p.hold_other_changes for _, p in rows))


class TestNavd(unittest.TestCase):
  def test_direction_is_the_exit_not_the_entry(self):
    for angle, expected in ((60, "right"), (90, "right"), (120, "right"), (180, "straight"), (210, "straight"), (270, "left"), (350, "uturn")):
      with self.subTest(angle=angle):
        inst = instruction(roundabout_route(angle), 0, (0.0, -330.0))
        self.assertEqual((inst.maneuverType, inst.maneuverModifier), ("roundabout", expected))

  def test_exit_angle_without_an_exit_step(self):
    for degrees, expected in ((90, "right"), (180, "straight"), (270, "left"), (358, "uturn"), (None, "right")):
      with self.subTest(degrees=degrees):
        self.assertEqual(instruction(roundabout_route(180, degrees, exits=False), 0, (0.0, -330.0)).maneuverModifier, expected)

  def test_exit_is_announced_inside_the_circle(self):
    inst = instruction(roundabout_route(180), 1, (RADIUS_M, 0.0))
    self.assertEqual((inst.maneuverType, inst.maneuverModifier), ("exit roundabout", "right"))
    self.assertAlmostEqual(inst.maneuverDistance, RADIUS_M * math.pi / 2, delta=2.0)

  def test_lanes_are_known_before_the_banner_shows_them(self):
    lanes = [{"valid": True, "indications": ["left", "straight"]}, {"valid": True, "indications": ["straight"]}, {"valid": False, "indications": ["right"]}]
    inst = instruction(roundabout_route(180, lanes=lanes), 0, (0.0, -330.0))
    self.assertEqual([(ln.active, [str(d) for d in ln.directions]) for ln in inst.lanes],
                     [(True, ["left", "straight"]), (True, ["straight"]), (False, ["right"])])

  def test_exit_steps_are_requested(self):
    engine = RouteEngine(MagicMock(), MagicMock(), params=MagicMock(get=MagicMock(return_value=None)))
    engine.last_position, engine.api = (55.0, 25.0), MagicMock()
    with patch("openpilot.selfdrive.navigation.navd.requests.get") as get:
      get.return_value.json.return_value = {"routes": []}
      get.return_value.status_code = 200
      with patch.object(engine, "_apply_offline_route", return_value=False):
        engine.calculate_route((55.1, 25.1))
    self.assertEqual(get.call_args.kwargs["params"]["roundabout_exits"], "true")


def offline_roundabout(split_m=12.0):
  """Four roads into a circle with separate entry and exit arms, driven on the right. The roads start and end 300 m away."""
  m = 1 / 111195.0
  nodes, edges = [], []

  def node(name, east, north):
    nodes.append({"id": name, "lat": 25.0 + north * m, "lon": 55.0 + east * m / math.cos(math.radians(25.0))})

  def edge(a, b, **kw):
    pa, pb = (next(n for n in nodes if n["id"] == x) for x in (a, b))
    bearing = math.degrees(math.atan2((pb["lon"] - pa["lon"]) * math.cos(math.radians(25.0)), pb["lat"] - pa["lat"])) % 360.0
    edges.append({"from": a, "to": b, "bidirectional": False, "bearing": bearing, "name": f"{a}-{b}", **kw})

  arms = {"e": 0.0, "n": 90.0, "w": 180.0, "s": 270.0}
  ring = []
  for arm, angle in arms.items():
    a = math.radians(angle)
    split = math.asin(split_m / RADIUS_M)
    # Counter-clockwise, an arm's exit comes before its entry
    for kind, at in (("out", a - split), ("in", a + split)):
      ring.append(f"{arm}_{kind}")
      node(ring[-1], RADIUS_M * math.cos(at), RADIUS_M * math.sin(at))
    for name in (f"{arm}_from", f"{arm}_to"):
      node(name, 300.0 * math.cos(a), 300.0 * math.sin(a))
    near = (RADIUS_M + 40.0) / 300.0  # where the arm splits
    shape = [(25.0 + (nodes[-1]["lat"] - 25.0) * near, 55.0 + (nodes[-1]["lon"] - 55.0) * near)]
    edge(f"{arm}_from", f"{arm}_in", shape=shape)
    edge(f"{arm}_out", f"{arm}_to", shape=shape)
  for a, b in zip(ring, ring[1:] + ring[:1], strict=True):
    edge(a, b, roundabout=True)
  return UAEOfflineRouter({"nodes": nodes, "edges": edges})


def offline_plan(router, arm):
  with patch.object(router, "nearest_candidates", side_effect=[[router.nodes["s_from"]], [router.nodes[f"{arm}_to"]]]):
    return router.route(0.0, 0.0, 1.0, 1.0)


class TestOffline(unittest.TestCase):
  def test_one_maneuver_in_and_one_out(self):
    for split in (4.0, 12.0):
      router = offline_roundabout(split)
      for arm, way in (("e", "right"), ("n", "straight"), ("w", "left"), ("s", "uturn")):
        with self.subTest(arm=arm, split=split):
          maneuvers = [(s.node_id, s.maneuver_type, s.maneuver_modifier) for s in offline_plan(router, arm).steps if is_maneuver(s)]
          self.assertEqual(maneuvers, [("s_in", "roundabout", way), (f"{arm}_out", "exit roundabout", "right"), (f"{arm}_to", "arrive", "straight")])

  def test_navd_passes_it_on(self):
    router = offline_roundabout()
    plan = offline_plan(router, "w")
    engine = RouteEngine(MagicMock(), MagicMock(), params=MagicMock(get=MagicMock(return_value=None)))
    engine.last_position = (55.0, 25.0 - 250.0 / 111195.0)
    with patch("openpilot.selfdrive.heliora.offline_nav.UAEOfflineRouter", return_value=MagicMock(route=MagicMock(return_value=plan))):
      self.assertTrue(engine._apply_offline_route((54.99, 25.0)))
    engine.send_instruction()
    inst = engine.pm.send.call_args.args[1].navInstruction
    self.assertEqual((inst.maneuverType, inst.maneuverModifier), ("roundabout", "left"))
    self.assertAlmostEqual(inst.maneuverDistance, 250.0 - RADIUS_M, delta=5.0)
    # The lane rules act on it: get in the left lane before the entry
    planner = NavLaneChangePlanner()
    for t in range(20):
      plan = planner.update(NavLaneInputs(t=t * 0.05, v_ego=14.0, maneuver_type=inst.maneuverType, modifier=inst.maneuverModifier,
                                          distance_m=180.0, lane_left=True, lane_right=False))
    self.assertIn("left", plan.advisory.lower())

  def test_real_roundabouts(self):
    router = UAEOfflineRouter()
    circle = {n for n, edges in router.adj.items() for e in edges if e.roundabout and 24.0 <= router.nodes[n].lat <= 24.45 and router.nodes[n].lon >= 55.45}
    self.assertGreater(len(circle), 1000)
    steps = router.route(24.2220, 55.7820, 24.1780, 55.7390).steps
    entries = [s for s in steps if s.maneuver_type == "roundabout"]
    self.assertTrue(entries)
    self.assertTrue(all(s.node_id in circle for s in entries))
    self.assertFalse([s for s in steps if s.maneuver_type == "turn" and s.node_id in circle])


if __name__ == "__main__":
  unittest.main()
