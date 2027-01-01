import unittest

from tools.heliora_sim.free_road_sim import run


class TestFreeRoadSim(unittest.TestCase):
  def test_gives_way_on_a_narrow_road(self):
    result = run("oncoming_narrow", 6)
    self.assertEqual((result["crashes"], result["stopped"], result["driving_at_the_end"]), (0, 6, 6))

  def test_slows_for_a_tight_gap(self):
    self.assertGreaterEqual(run("tight_gap", 6)["slowed_over_1_mps"], 5)

  def test_leaves_other_roads_alone(self):
    for kind in ("wide_road", "marked_road"):
      self.assertEqual(run(kind, 4)["slowed_over_1_mps"], 0, kind)


if __name__ == "__main__":
  unittest.main()
