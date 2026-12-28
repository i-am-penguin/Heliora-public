"""The simulators can brake with the car's own planner."""
import unittest
from unittest.mock import patch

from tools.heliora_sim.braking_scenarios import build_scenes, run_scene
from tools.heliora_sim.branch_hooks import load_branch_stack
from tools.heliora_sim.car_planner import use_car_planner
from tools.heliora_sim.physics import EgoState, TrafficActor
from tools.heliora_sim.scenarios import build_scenarios, run_scenario


class TestCarPlanner(unittest.TestCase):
  @classmethod
  def setUpClass(cls):
    cls.stack = load_branch_stack()
    use_car_planner(cls.stack)
    cls.scenes = {s.name: s for s in build_scenes()}

  def test_brakes_for_slowing_lead_without_contact(self):
    row = run_scene(self.scenes["slowing_lead_80_2"], self.stack)
    self.assertEqual(row["collisions"], 0)
    self.assertLess(row["min_accel_mps2"], -1.0)

  def test_runs_are_repeatable(self):
    scene = self.scenes["cut_in_80_4"]
    self.assertEqual(run_scene(scene, self.stack, seed=2), run_scene(scene, self.stack, seed=2))

  def test_only_vehicles_in_range_and_unhidden_are_seen(self):
    driver = self.stack.car_planner
    driver.reset(20.0)
    ego = EgoState(v=20.0)
    actors = [
      TrafficActor("lead", s=40.0, d=0.0, v=20.0),
      TrafficActor("hidden", s=60.0, d=0.0, v=20.0),
      TrafficActor("far", s=300.0, d=3.0, v=20.0),
      TrafficActor("walker", s=30.0, d=3.0, v=1.0, kind="pedestrian", length_m=0.6, width_m=0.6),
    ]
    seen = {name for _ in range(20) for name, *_ in driver._measure(ego, actors)}
    self.assertEqual(seen, {"lead"})

  def test_suite_uses_the_planner_and_not_the_overlay(self):
    with patch.object(self.stack.long_safety_obj, "apply_lead", side_effect=AssertionError("overlay called")):
      row = run_scenario(next(s for s in build_scenarios() if s.name == "straight_100"), self.stack)
    self.assertEqual(row["status"], "PASS")


if __name__ == "__main__":
  unittest.main()
