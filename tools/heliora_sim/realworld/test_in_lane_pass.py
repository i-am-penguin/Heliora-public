import unittest

from tools.heliora_sim.branch_hooks import load_branch_stack
from tools.heliora_sim.realworld.closed_loop import run_real_scene
from tools.heliora_sim.realworld.in_lane_pass_suite import build


class TestInLanePassSuite(unittest.TestCase):
  def test_passes_a_stopped_car_without_leaving_the_lane(self):
    stack = load_branch_stack()
    for index in (1, 6, 7, 10):  # these touch the stopped car when the car stays centered
      with self.subTest(index=index):
        row = run_real_scene(build("next_lane_empty", index), stack)
        self.assertEqual((row["collisions"], row["lane_departures"], row["harsh_brakes"]), (0, 0, 0), row["notes"])


if __name__ == "__main__":
  unittest.main()
