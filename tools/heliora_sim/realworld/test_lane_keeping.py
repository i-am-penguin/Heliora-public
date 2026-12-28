import unittest

from tools.heliora_sim.branch_hooks import load_branch_stack
from tools.heliora_sim.realworld.closed_loop import run_real_scene
from tools.heliora_sim.realworld.lane_keeping_suite import KINDS, build


class TestLaneKeeping(unittest.TestCase):
  def test_stays_in_lane_without_harsh_braking(self):
    stack = load_branch_stack()
    for kind in KINDS:
      for index in range(4):
        with self.subTest(kind=kind, index=index):
          row = run_real_scene(build(kind, index), stack)
          self.assertEqual((row["lane_departures"], row["collisions"], row["harsh_brakes"]), (0, 0, 0), row["notes"])


if __name__ == "__main__":
  unittest.main()
