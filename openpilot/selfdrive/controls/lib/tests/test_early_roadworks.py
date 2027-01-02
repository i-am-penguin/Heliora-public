import math
import unittest
from types import SimpleNamespace

from openpilot.common.params import Params, UnknownKeyName
from openpilot.common.realtime import DT_MDL
from openpilot.selfdrive.controls.lib.early_roadworks import (
  COMFORT_JERK, MAX_DECEL, URGENT_JERK, EarlyRoadworks, closing_on_debris, taper_distance,
)
from openpilot.selfdrive.controls.lib.longitudinal_planner import LongitudinalPlanner
from openpilot.selfdrive.controls.lib.road_obstacles import CAMERA_TO_BUMPER_M, Obstacle, RoadObstacles


def put(road, cls, points, looks=2, stands=None):
  for x, y in points:
    road.found.append(Obstacle(cls, road.travelled + x, y, 1.0, 0.2, road.travelled + x, road.travelled, road.t,
                               looks=looks, stands=(cls == "cone") if stands is None else stands))


class TestEarlyRoadworks(unittest.TestCase):
  def setUp(self):
    self.road = RoadObstacles(DT_MDL)
    self.early = EarlyRoadworks(DT_MDL)

  def test_confirmed_central_cone_starts_braking_earlier(self):
    put(self.road, "cone", [(65.0, 0.0)])
    # Required deceleration is below the existing 1.2 m/s^2 threshold.
    self.assertEqual(self.road._needed(12.0), math.inf)
    self.assertLess(self.early.needed(self.road, 12.0), 0.0)

  def test_single_sighting_and_objects_beside_the_lane_do_not_start_it(self):
    put(self.road, "cone", [(30.0, 0.0)], looks=1)
    put(self.road, "debris", [(25.0, 3.2), (25.0, -1.55), (25.0, 0.85)])
    self.assertEqual(self.early.needed(self.road, 12.0), math.inf)

  def test_tapers_and_parallel_rows(self):
    for side in (-1.0, 1.0):
      with self.subTest(side=side):
        road = RoadObstacles(DT_MDL)
        put(road, "cone", [(10.0 + 8.0 * i, side * (2.6 - 0.48 * i)) for i in range(6)])
        self.assertTrue(math.isfinite(taper_distance(road)))
        self.assertLessEqual(abs(self.early.needed(road, 16.0)), 1.8)

        road = RoadObstacles(DT_MDL)
        put(road, "cone", [(10.0 + 10.0 * i, side * 2.1) for i in range(5)])
        self.assertEqual(taper_distance(road), math.inf)

        road = RoadObstacles(DT_MDL)
        put(road, "cone", [(10.0 + 8.0 * i, side * (1.4 + 0.4 * i)) for i in range(5)])
        self.assertEqual(taper_distance(road), math.inf)

  def test_open_corridor_between_two_rows(self):
    put(self.road, "cone", [(10.0, 2.3), (20.0, 2.0), (30.0, 1.7), (40.0, 1.3)])
    put(self.road, "cone", [(10.0, -1.9), (20.0, -1.9), (30.0, -1.9), (40.0, -1.9)])
    self.assertEqual(taper_distance(self.road), math.inf)

  def observe(self, speeds, y=0.0, seconds=0.3, std=5.0):
    v = 14.0
    for frame in range(round(seconds / DT_MDL)):
      t = (frame + 1) * DT_MDL
      tracks = [SimpleNamespace(**{"class": "debris"}, trackId=1, dRel=45.0 + CAMERA_TO_BUMPER_M + (speeds - v) * t,
                                yRel=y, prob=0.8, dRelStd=std, yRelStd=0.2)]
      self.road.update(SimpleNamespace(available=True, frameAgeMs=0.0, tracks=tracks), v)
    return v

  def test_briefly_seen_central_debris(self):
    v = self.observe(0.0)
    o, = self.road.found
    self.assertFalse(o.stands)
    self.assertGreaterEqual(o.looks, 3)
    self.assertTrue(closing_on_debris(o))
    a = self.early.needed(self.road, v)
    self.assertLess(a, 0.0)
    self.assertGreaterEqual(a, -1.2)

  def test_luggage_moving_with_us_is_ignored(self):
    for y in (0.0, -2.4):
      self.road.reset()
      v = self.observe(14.0, y=y, seconds=2.0, std=1.0)
      self.assertFalse(closing_on_debris(self.road.found[0]))
      self.assertEqual(self.early.needed(self.road, v), math.inf)

  def test_single_noisy_cone_at_the_edge_is_ignored_only_when_enabled(self):
    put(self.road, "cone", [(15.0, -1.9), (25.0, -1.9), (35.0, 1.9)])
    put(self.road, "cone", [(20.0, -0.9)], looks=1)
    self.road.found[-1].y_std = 0.3
    self.assertIn(self.road.found[-1], self.road.in_way)
    self.road.early = True
    self.assertNotIn(self.road.found[-1], self.road.in_way)
    # Once it is seen again in the same place, it counts.
    self.road.found[-1].looks = 2
    self.assertIn(self.road.found[-1], self.road.in_way)

  def test_central_single_cone_in_a_row_still_counts(self):
    put(self.road, "cone", [(15.0, -1.9), (25.0, -1.9)])
    put(self.road, "cone", [(20.0, 0.0)], looks=1)
    self.road.early = True
    self.assertIn(self.road.found[-1], self.road.in_way)

  def test_low_speed_beside_a_cone(self):
    for y, limited in ((1.25, True), (0.0, False)):
      with self.subTest(y=y):
        road = RoadObstacles(DT_MDL)
        put(road, "cone", [(4.5, y)], looks=3)
        original = road._needed(2.5)
        road.early = True
        if limited:
          self.assertEqual(road._needed(2.5), -0.5)
          self.assertTrue(math.isfinite(original))
        else:
          self.assertEqual(road._needed(2.5), original)
        road.early = False
        self.assertEqual(road._needed(2.5), original)

  def test_braking_is_bounded_and_gradual_and_driver_can_override(self):
    put(self.road, "cone", [(8.0, 0.0)], looks=3)
    self.assertEqual(self.early.update(self.road, 15.0, False), math.inf)
    prev = 0.0
    for _ in range(100):
      a = self.early.update(self.road, 15.0, True)
      self.assertGreaterEqual(a, -MAX_DECEL)
      self.assertLessEqual(a, 0.0)
      self.assertLessEqual(abs(a - prev), URGENT_JERK * DT_MDL + 1e-9)
      prev = a
    self.assertEqual(self.early.update(self.road, 15.0, False), math.inf)

    road = RoadObstacles(DT_MDL)
    put(road, "cone", [(65.0, 0.0)])
    self.assertLessEqual(abs(self.early.update(road, 12.0, True)), COMFORT_JERK * DT_MDL + 1e-9)

    road.found = []
    prev = self.early.a
    for _ in range(100):
      a = self.early.update(road, 12.0, True)
      if not math.isfinite(a):
        break
      self.assertGreaterEqual(a, prev)
      prev = a
    self.assertEqual(self.early.a, math.inf)

  def test_default_and_older_params_library_leave_it_off(self):
    class FakeParams:
      def __init__(self, mode):
        self.mode = mode
      def get_bool(self, key):
        if key == "HelioraEarlyRoadworks":
          if self.mode == "old":
            raise UnknownKeyName(key)
          return self.mode == "on"
        return False
      def get(self, key, **kwargs):
        return 0

    for mode, longitudinal, expected in (("default", True, False), ("old", True, False), ("on", True, True), ("on", False, False)):
      with self.subTest(mode=mode, longitudinal=longitudinal):
        planner = SimpleNamespace(params=FakeParams(mode), CP=SimpleNamespace(openpilotLongitudinalControl=longitudinal))
        LongitudinalPlanner.update_uae_params(planner)
        self.assertEqual(planner.early_roadworks_enabled, expected)

    from tools.heliora_sim.road_test.car import use_private_params
    use_private_params()
    try:
      self.assertFalse(Params().get_bool("HelioraEarlyRoadworks"))
    except UnknownKeyName:
      pass  # older prebuilt library; the planner treats this as off
