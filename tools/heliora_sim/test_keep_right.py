import unittest

from tools.heliora_sim.keep_right_sim import MOVES, STAYS, run


class TestKeepRightSim(unittest.TestCase):
  def test_moves_to_the_right_and_leaves_room(self):
    for kind in MOVES:
      with self.subTest(kind):
        result = run(kind, 6)
        self.assertGreaterEqual(result["moved_over_0.3m"], 5)  # at 60 km/h it keeps to the middle of a 7 m road
        self.assertGreater(result["min_right_gap_m"], 0.4)
        self.assertLess(result["max_sideways_speed"], 0.6)

  def test_does_nothing_elsewhere(self):
    for kind in STAYS:
      with self.subTest(kind):
        self.assertEqual(run(kind, 4)["moved_max_m"], 0.0)


if __name__ == "__main__":
  unittest.main()
