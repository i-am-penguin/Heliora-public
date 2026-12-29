"""Closed-loop limits on how the car's planner brakes behind traffic."""
import unittest

from tools.heliora_sim.braking_scenarios import build_scenes, run_scene
from tools.heliora_sim.branch_hooks import load_branch_stack
from tools.heliora_sim.car_planner import use_car_planner


class TestBrakingSmoothness(unittest.TestCase):
  @classmethod
  def setUpClass(cls):
    cls.stack = load_branch_stack()
    use_car_planner(cls.stack)
    cls.scenes = {s.name: s for s in build_scenes()}

  def test_ordinary_braking_is_smooth(self):
    for name in ("slowing_lead_50_2", "slowing_lead_80_2", "slowing_lead_120_3", "cut_in_120_8", "stop_and_go_8", "night_slowing_lead"):
      with self.subTest(name):
        row = run_scene(self.scenes[name], self.stack)
        self.assertEqual(row["collisions"], 0)
        self.assertEqual(row["harsh_brakes"], 0)
        self.assertEqual(row["brake_pulses"], 0)
        self.assertLess(row["peak_jerk_mps3"], 2.7)

  def test_brakes_stay_on_behind_a_stopped_queue(self):
    for seed in (1, 2, 3):
      row = run_scene(self.scenes["stopped_queue_80"], self.stack, seed)
      self.assertEqual(row["standstill_releases"], 0)
      self.assertGreater(row["min_gap_m"], 3.0)

  def test_emergency_still_gets_full_braking(self):
    for name in ("panic_lead_50", "cut_in_50_8", "stopped_queue_90"):
      with self.subTest(name):
        row = run_scene(self.scenes[name], self.stack)
        self.assertEqual(row["collisions"], 0)
        self.assertLessEqual(row["min_accel_mps2"], -3.4)

  def test_highway_congestion(self):
    for name in ("congestion_stops_120", "congestion_crawls_140"):
      with self.subTest(name):
        row = run_scene(self.scenes[name], self.stack)
        self.assertEqual((row["collisions"], row["harsh_brakes"]), (0, 0))
    # The lead swerves and shows a stopped queue 105 m ahead. From 120 km/h that was a hit at 30 km/h.
    self.assertLess(run_scene(self.scenes["congestion_reveal_120"], self.stack)["impact_mps"], 3.0)


if __name__ == "__main__":
  unittest.main()
