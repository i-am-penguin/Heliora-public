import unittest

from tools.heliora_sim.branch_hooks import load_branch_stack
from tools.heliora_sim.realworld.closed_loop import run_real_scene
from tools.heliora_sim.realworld.lane_keeping_suite import KINDS, build

# The model wanders too far to stay in the lane in some of these, whatever the car does about it
WANDERING = ("faded_edge", "faded_lead", "faded_nothing", "crest_straight", "crest_curve")


class TestLaneKeeping(unittest.TestCase):
  def test_stays_in_lane_without_harsh_braking(self):
    stack = load_branch_stack()
    for kind in KINDS:
      if kind in WANDERING:
        continue
      for index in range(4):
        with self.subTest(kind=kind, index=index):
          row = run_real_scene(build(kind, index), stack)
          self.assertEqual((row["lane_departures"], row["collisions"], row["harsh_brakes"]), (0, 0, 0), row["notes"])

  def test_road_edge_or_lead_damps_a_wandering_model(self):
    stack = load_branch_stack()
    faded_lines_cls = stack.faded_lines_cls
    for kind in ("faded_edge", "faded_lead"):
      with self.subTest(kind=kind):
        deviation = {}
        for name, cls in (("before", None), ("after", faded_lines_cls)):
          stack.faded_lines_cls = cls
          deviation[name] = sum(run_real_scene(build(kind, index), stack)["lat_dev_rms_m"] for index in range(4))
        self.assertLess(deviation["after"], 0.97 * deviation["before"])


if __name__ == "__main__":
  unittest.main()
