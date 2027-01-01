import unittest
from types import SimpleNamespace
from typing import Any

import numpy as np

from openpilot.common.realtime import DT_MDL
from openpilot.selfdrive.modeld.in_lane_pass import CONFIRM_TIME, HALF_CAR_WIDTHS, HARD_MARGIN, MAX_REQUEST, InLanePass
from openpilot.selfdrive.modeld.lateral_offset import MIN_OPPOSITE_LANE_CLEARANCE, PASS_OFFSET_ACCEL, PASS_OFFSET_RATE, LaneGeometry, LateralBufferController

V_EGO = 25.0
LINE_X = np.linspace(0.0, 150.0, 33)
STRAIGHT = np.zeros(33)


def stopped_car(distance=60.0, left=2.0, speed=0.0, prob=0.9):
  return SimpleNamespace(prob=prob, x=[distance], y=[-left], v=[speed])


class TestInLanePass(unittest.TestCase):
  def setUp(self):
    self.in_lane_pass = InLanePass()

  def request(self, *leads, seconds=0.5, center=STRAIGHT, v_ego=V_EGO):
    lines = [SimpleNamespace(x=LINE_X, y=center + side * 1.825) for side in (-1.0, 1.0)]
    offset = None
    for _ in range(round(seconds / DT_MDL)):
      offset = self.in_lane_pass.update(leads, lines[0], lines[1], v_ego, DT_MDL)
    return offset

  def test_moves_away_from_either_side(self):
    self.assertLess(self.request(stopped_car(left=2.0)), -0.3)
    self.in_lane_pass.reset()
    self.assertGreater(self.request(stopped_car(left=-2.0)), 0.3)

  def test_stays_centered_when_there_is_no_room_in_the_lane(self):
    self.assertIsNone(self.request(stopped_car(left=HALF_CAR_WIDTHS + HARD_MARGIN - MAX_REQUEST - 0.05)))
    self.assertIsNone(self.request(stopped_car(left=0.0)))

  def test_ignores_cars_that_need_no_room(self):
    for lead in (stopped_car(left=2.6), stopped_car(speed=10.0), stopped_car(prob=0.3), stopped_car(distance=140.0)):
      self.in_lane_pass.reset()
      self.assertIsNone(self.request(lead))

  def test_moves_away_from_a_cone(self):
    lines = [SimpleNamespace(x=LINE_X, y=STRAIGHT + side * 1.825) for side in (-1.0, 1.0)]
    for side, half_width, moves in ((1.4, 0.2, True), (-1.4, 0.2, True), (0.5, 0.2, False), (2.2, 0.2, False)):
      with self.subTest(side=side):
        self.in_lane_pass.reset()
        offset = None
        for _ in range(10):
          offset = self.in_lane_pass.update((), lines[0], lines[1], V_EGO, DT_MDL, [(40.0, side, half_width)])
        if moves:
          assert offset is not None
          self.assertLess(offset * side, 0.0)
        else:
          self.assertIsNone(offset)

  def test_waits_for_a_steady_detection(self):
    self.assertIsNone(self.request(stopped_car(), seconds=CONFIRM_TIME - DT_MDL))

  def test_measures_from_the_lane_center_in_a_curve(self):
    center = -LINE_X ** 2 / 1000.0  # bends left, 3.6 m at 60 m
    self.assertLess(self.request(stopped_car(left=3.6 + 2.0), center=center), -0.3)
    self.in_lane_pass.reset()
    self.assertIsNone(self.request(stopped_car(left=2.0), center=center))

  def test_holds_until_the_car_is_passed(self):
    self.request(stopped_car(distance=20.0))
    self.assertIsNotNone(self.request(seconds=0.9))
    self.assertIsNone(self.request(seconds=0.4))

  def test_drops_a_far_car_that_disappears(self):
    self.request(stopped_car(distance=100.0))
    self.assertIsNone(self.request(seconds=1.2))


def lane(left=1.825, right=1.825, right_prob=0.9):
  return LaneGeometry(left_lane_y=-left, left_lane_prob=0.9, right_lane_y=right, right_lane_prob=right_prob)


class TestRequestedOffset(unittest.TestCase):
  def shift(self, requested, seconds=6.0, controller=None, **overrides):
    controller = controller or LateralBufferController()
    kwargs: dict[str, Any] = {"enabled": True, "lat_active": True, "v_ego": V_EGO, "left_blindspot": False, "right_blindspot": False,
                              "lane_change_active": False, "lanes": lane(), **overrides}
    return [controller.update(dt=DT_MDL, requested_offset=requested, **kwargs) for _ in range(round(seconds / DT_MDL))]

  def test_stays_inside_the_lane(self):
    for sign in (-1.0, 1.0):
      self.assertAlmostEqual(self.shift(sign * 5.0)[-1], sign * (1.825 - MIN_OPPOSITE_LANE_CLEARANCE))

  def test_narrow_lane_that_looks_wider_on_one_side(self):
    # a 3.1 m lane, while the image is shifted 0.4 m and the car has not moved yet
    self.assertAlmostEqual(self.shift(0.4, lanes=lane(left=1.95, right=1.15))[-1], 0.2)

  def test_needs_both_lane_lines(self):
    self.assertEqual(self.shift(0.4, lanes=lane(right_prob=0.2))[-1], 0.0)

  def test_moves_smoothly_both_ways(self):
    controller = LateralBufferController()
    offsets = [0.0] + self.shift(0.4, controller=controller) + self.shift(None, seconds=8.0, controller=controller)
    self.assertLessEqual(np.abs(np.diff(offsets)).max(), PASS_OFFSET_RATE * DT_MDL + 1e-9)
    self.assertLessEqual(np.abs(np.diff(offsets, 2)).max(), PASS_OFFSET_ACCEL * DT_MDL ** 2 + 1e-9)
    self.assertAlmostEqual(offsets[-1], 0.0)

  def test_image_turns_with_the_shift(self):
    controller = LateralBufferController()
    self.shift(0.4, seconds=0.5, controller=controller)
    self.assertAlmostEqual(controller.image_yaw(V_EGO), controller.offset_rate / V_EGO)
    self.assertGreater(controller.image_yaw(V_EGO), 0.0)
    self.shift(0.4, controller=controller)
    self.assertEqual(controller.image_yaw(V_EGO), 0.0)

  def test_never_moves_toward_a_car_beside(self):
    # the buffer alone would move right, toward the stopped car
    self.assertEqual(self.shift(0.4, left_blindspot=True)[-1], 0.0)
    self.assertEqual(self.shift(-0.4, right_blindspot=True)[-1], 0.0)
    self.assertEqual(self.shift(0.4, left_side_collision=True)[-1], 0.0)

  def test_off_when_disabled_or_changing_lanes(self):
    self.assertEqual(self.shift(0.4, enabled=False)[-1], 0.0)
    self.assertEqual(self.shift(0.4, lane_change_active=True)[-1], 0.0)

  def test_wins_over_the_buffer(self):
    self.assertGreater(self.shift(0.4, right_blindspot=True)[-1], 0.39)


if __name__ == "__main__":
  unittest.main()
