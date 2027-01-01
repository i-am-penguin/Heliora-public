"""The car's planner waits for oncoming traffic before it turns left, and doesn't stop for traffic that isn't in the way."""
import unittest

from tools.heliora_sim.branch_hooks import load_branch_stack
from tools.heliora_sim.car_planner import use_car_planner
from tools.heliora_sim.crossing_traffic_scenarios import build_scenes, run_scene


class TestCrossingTrafficScenarios(unittest.TestCase):
  @classmethod
  def setUpClass(cls):
    cls.stack = load_branch_stack()
    use_car_planner(cls.stack)
    cls.scenes = {s.name: s for s in build_scenes()}

  def test_waits_for_oncoming_traffic(self):
    self.assertTrue(run_scene(self.scenes["left_oncoming_40_0s"], self.stack, enabled=False)["collision"])
    for name in ("left_oncoming_40_0s", "left_oncoming_row_50"):
      with self.subTest(name):
        row = run_scene(self.scenes[name], self.stack)
        self.assertFalse(row["collision"])
        self.assertTrue(row["held"])
        self.assertGreater(row["gap_m"], 0.5)

  def test_drives_on(self):
    for name in ("left_empty_parked_cars", "right_oncoming_50", "straight_oncoming_60", "straight_waiting_at_side", "lane_change_oncoming_80"):
      with self.subTest(name):
        row = run_scene(self.scenes[name], self.stack)
        self.assertIsNone(row["stopped_before_m"])
        self.assertLess(row["lost_kph"], 1.0)


if __name__ == "__main__":
  unittest.main()
