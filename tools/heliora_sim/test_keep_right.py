import unittest

from tools.heliora_sim.keep_right_sim import MOVES, STAYS, run


class TestKeepRightSim(unittest.TestCase):
  def test_moves_to_the_right_and_leaves_room(self):
    for kind in MOVES:
      with self.subTest(kind):
        result = run(kind, 6)
        self.assertEqual(result["moved_over_0.3m"], 6)
        self.assertGreater(result["min_right_gap_m"], 0.4)
        self.assertLess(result["max_sideways_speed"], 0.6)

  def test_does_nothing_elsewhere(self):
    for kind in STAYS:
      with self.subTest(kind):
        self.assertEqual(run(kind, 4)["moved_max_m"], 0.0)


if __name__ == "__main__":
  unittest.main()
