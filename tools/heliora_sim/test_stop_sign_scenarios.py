"""The car's planner stops at its own stop signs and at nothing that only looks like one."""
import unittest

from tools.heliora_sim.branch_hooks import load_branch_stack
from tools.heliora_sim.car_planner import use_car_planner
from tools.heliora_sim.stop_sign_scenarios import build_scenes, run_scene


class TestStopSignScenarios(unittest.TestCase):
  @classmethod
  def setUpClass(cls):
    cls.stack = load_branch_stack()
    use_car_planner(cls.stack)
    cls.scenes = {s.name: s for s in build_scenes()}

  def test_stops_before_the_sign(self):
    self.assertIsNone(run_scene(self.scenes["stop_day_40"], self.stack, enabled=False)["stopped_before_sign_m"])
    for name in ("stop_day_30", "stop_day_40", "stop_night_30"):
      with self.subTest(name):
        row = run_scene(self.scenes[name], self.stack)
        self.assertIsNotNone(row["stopped_before_sign_m"])
        self.assertTrue(1.0 < row["stopped_before_sign_m"] < 8.0)

  def test_drives_on(self):
    for name in ("on_other_road_40", "on_roadworks_60", "on_speed_limit_60", "on_highway_110"):
      with self.subTest(name):
        self.assertLess(run_scene(self.scenes[name], self.stack)["lost_kph"], 1.0)

  def test_stops_for_a_school_bus_and_slows_for_give_way(self):
    self.assertGreater(run_scene(self.scenes["bus_oncoming_30"], self.stack)["stopped_before_sign_m"], 1.0)
    row = run_scene(self.scenes["give_way_40"], self.stack)
    self.assertIsNone(row["stopped_before_sign_m"])
    self.assertGreater(row["lost_kph"], 5.0)

  def test_stops_again_behind_a_queue(self):
    row = run_scene(self.scenes["traffic_queue_40"], self.stack)
    self.assertGreater(row["min_gap_m"], 2.0)
    self.assertGreater(row["stopped_before_sign_m"], 1.0)


if __name__ == "__main__":
  unittest.main()
