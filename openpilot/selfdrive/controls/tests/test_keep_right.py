import unittest
from types import SimpleNamespace

import numpy as np

from openpilot.selfdrive.controls.lib.keep_right import MAX_LAT_ACCEL, MAX_SCAN_AGE, MAX_UNDO_LAT_ACCEL, KeepRight
from openpilot.selfdrive.heliora.road_vision import DISTANCES

DT = 0.01
SPEED = 10.0


def model(line_prob=0.1):
  x = np.linspace(0.0, 100.0, 33)
  return SimpleNamespace(position=SimpleNamespace(x=x, y=np.zeros(33)), laneLineProbs=[0.0, line_prob, 0.0, 0.0])


def steer(keep, left, right, seconds=4.0, scans=True, speed=SPEED, allowed=True, line_prob=0.1, model_curvature=0.0):
  """Drives straight past steady edges and returns the sideways acceleration that KeepRight asks for."""
  curvature = model_curvature
  for i in range(int(seconds / DT)):
    if scans and i % 25 == 0:
      keep.add_scan(DISTANCES, np.full(len(DISTANCES), -left), np.full(len(DISTANCES), right), 0.0, speed, 0.0)
    curvature = keep.update(model(line_prob), i % 5 == 0, model_curvature, 0.0, speed, allowed)
  return (curvature - model_curvature) * speed ** 2


class TestKeepRight(unittest.TestCase):
  def test_moves_right_from_the_middle(self):
    accel = steer(KeepRight(DT), 4.0, 4.0)
    self.assertGreater(accel, 0.2)
    self.assertLessEqual(accel, MAX_LAT_ACCEL)

  def test_stays_where_people_drive(self):
    for width, right in ((6.0, 2.2), (7.0, 2.6), (8.0, 2.9)):
      self.assertEqual(steer(KeepRight(DT), width - right, right), 0.0, width)

  def test_does_nothing_where_there_is_no_right_half(self):
    for name, args in {"one narrow lane": (2.3, 2.3), "open area": (10.0, 10.0), "no left edge": (np.nan, 4.0),
                       "no right edge": (4.0, np.nan)}.items():
      self.assertEqual(steer(KeepRight(DT), *args), 0.0, name)

  def test_does_nothing_with_a_clear_line(self):
    self.assertEqual(steer(KeepRight(DT), 4.0, 4.0, line_prob=0.8), 0.0)

  def test_does_nothing_when_not_allowed(self):
    self.assertEqual(steer(KeepRight(DT), 4.0, 4.0, allowed=False), 0.0)
    self.assertEqual(steer(KeepRight(DT), 4.0, 4.0, speed=25.0), 0.0)
    self.assertEqual(steer(KeepRight(DT), 4.0, 4.0, model_curvature=0.03), 0.0)

  def test_stops_without_new_scans(self):
    keep = KeepRight(DT)
    self.assertGreater(steer(keep, 4.0, 4.0), 0.2)
    self.assertLess(abs(steer(keep, 4.0, 4.0, seconds=MAX_SCAN_AGE + 4.0, scans=False)), 0.01)
    self.assertFalse(keep.active)

  def test_an_oncoming_car_does_not_stop_it(self):
    keep = KeepRight(DT)
    steer(keep, 4.0, 4.0)
    self.assertGreater(steer(keep, 1.2, 4.0, seconds=2.0), 0.2)

  def test_makes_room_for_a_parked_car_after_moving_over(self):
    keep = KeepRight(DT)
    steer(keep, 4.0, 4.0)
    accel = steer(keep, 6.0, 1.2, seconds=2.0)
    self.assertLess(accel, -0.3)
    self.assertGreaterEqual(accel, -MAX_UNDO_LAT_ACCEL)

  def test_leaves_parked_cars_to_the_model_otherwise(self):
    self.assertEqual(steer(KeepRight(DT), 6.0, 1.2), 0.0)

  def test_never_undoes_into_oncoming_traffic(self):
    keep = KeepRight(DT)
    steer(keep, 4.0, 4.0)
    self.assertGreaterEqual(steer(keep, 1.5, 1.2, seconds=4.0), -0.01)


if __name__ == "__main__":
  unittest.main()
