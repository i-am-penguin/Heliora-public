"""The car's planner slows for bumps and shrugs off false ones."""
import unittest

from tools.heliora_sim.branch_hooks import load_branch_stack
from tools.heliora_sim.car_planner import use_car_planner
from tools.heliora_sim.speed_bump_scenarios import build_scenes, run_scene


class TestSpeedBumpScenarios(unittest.TestCase):
  @classmethod
  def setUpClass(cls):
    cls.stack = load_branch_stack()
    use_car_planner(cls.stack)
    cls.scenes = {s.name: s for s in build_scenes()}

  def test_slows_for_an_unpainted_bump(self):
    before = run_scene(self.scenes["bump_day_40"], self.stack, enabled=False)
    after = run_scene(self.scenes["bump_day_40"], self.stack)
    self.assertGreater(before["bump_kph"], 39.0)
    self.assertLess(after["bump_kph"], 30.0)
    self.assertGreater(after["end_kph"], 35.0)

  def test_false_bumps_never_brake_hard(self):
    for name, hardest in (("false_flicker_50", -0.1), ("false_reflection_50", -0.1), ("false_highway_120", -0.1), ("false_convincing_50", -2.1)):
      with self.subTest(name):
        self.assertGreater(run_scene(self.scenes[name], self.stack)["hardest_mps2"], hardest)

  def test_lead_wins_over_a_bump(self):
    row = run_scene(self.scenes["traffic_panic_lead_50"], self.stack)
    self.assertGreater(row["min_gap_m"], 0.0)
    self.assertLess(row["hardest_mps2"], -3.0)


if __name__ == "__main__":
  unittest.main()
