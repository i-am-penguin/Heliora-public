import math
import time
import unittest

import numpy as np

from openpilot.cereal import custom
from openpilot.common.realtime import DT_MDL
from openpilot.selfdrive.controls.lib.crossing_traffic import MAX_DECEL, CrossingTraffic

LANE_M = 3.65


def track(i, d, y, view="road", prob=0.8, cls="vehicle"):
  """``y`` is positive to the right here."""
  return {"trackId": i, "class": cls, "dRel": d, "yRel": -y, "dRelStd": 0.04 * d, "yRelStd": 0.4, "prob": prob, "sourceCamera": view}


def turn_path(way, start):
  """Straight on to ``start``, then a quarter circle."""
  side, radius = {"left": (-1.0, 11.0), "right": (1.0, 7.0)}[way]
  a = np.linspace(0.0, math.pi / 2, 20)
  x = np.concatenate([np.linspace(0.0, max(start, 1.0), 8)[:-1], max(start, 1.0) + radius * np.sin(a), np.full(10, max(start, 1.0) + radius)])
  y = side * np.concatenate([np.zeros(7), radius * (1.0 - np.cos(a)), radius + np.arange(1.0, 21.0, 2.0)])
  return x, y


class Junction:
  """We drive towards a junction at 25 m and follow what the rule allows."""

  def __init__(self, way="", v=8.0, start=25.0):
    self.rule, self.way, self.v, self.d, self.cycle, self.msg = CrossingTraffic(), way, v, start, 0, None
    self.v0, self.accels, self.hold = v, [], False

  def step(self, others=(), **kw):
    """``others``: functions of time that give the position ahead of the junction and to the right."""
    if self.cycle % 4 == 0:
      seen = [(i, *f(self.cycle * DT_MDL)) for i, f in enumerate(others)]
      self.msg = custom.HelioraObjectTracks.new_message(available=True)
      self.msg.tracks = [track(100 * self.cycle + i, self.d + x, y) for i, x, y in seen if self.d + x > 3.0]
    self.cycle += 1
    path = turn_path(self.way, self.d) if self.way else (np.arange(0.0, 60.0), np.zeros(60))
    limit, self.hold = self.rule.update(self.msg, 0.0, self.v, 0.0, *path, turn=self.way, **kw)
    self.accels.append(min(limit, 1.0 if self.v < self.v0 else 0.0))
    self.v = max(0.0, self.v + self.accels[-1] * DT_MDL)
    self.d -= self.v * DT_MDL

  def run(self, seconds, others=(), **kw):
    for _ in range(round(seconds / DT_MDL)):
      self.step(others, **kw)
    return self


def oncoming(x0, v, y=-LANE_M):
  return lambda t: (x0 - v * t, y)


class TestCrossingTraffic(unittest.TestCase):
  def test_left_turn_waits_for_oncoming_traffic_until_the_driver_says_go(self):
    j = Junction("left").run(8.0, [oncoming(70.0, 11.0)])
    self.assertLess(j.v, 0.1)
    self.assertGreater(j.d, -3.0)  # still on our side of the road
    self.assertGreaterEqual(min(j.accels), -MAX_DECEL)
    self.assertIn("accelerator", j.rule.advisory)
    j.run(10.0)
    self.assertTrue(j.hold)  # nobody in the picture doesn't mean that the way is clear
    j.run(0.2, gas_pressed=True)
    self.assertFalse(j.hold)
    j.run(3.0)
    self.assertGreater(j.v, 2.0)

  def test_turns_without_waiting_when_nobody_comes(self):
    for name, way, others in (("nobody", "left", []), ("right turn", "right", [oncoming(50.0, 11.0)]),
                              ("parked", "left", [oncoming(x, 0.0, -2 * LANE_M) for x in (20.0, 27.0, 34.0)]),
                              ("already through", "left", [oncoming(-6.0, 11.0)])):
      with self.subTest(name):
        self.assertGreater(min(Junction(way).run(2.5, others).accels), -1.5)
        self.assertFalse(Junction(way).run(2.5, others).hold)

  def test_green_light(self):
    j = Junction("left").run(8.0, [oncoming(70.0, 11.0)], light=True)
    self.assertLess(j.v, 0.1)
    self.assertTrue(j.hold)
    j = Junction("left", v=0.0, start=3.0).run(2.0, light=True)
    self.assertFalse(j.hold)  # somebody else decided to stop here, and the light says when to go

  def test_standing_at_a_turn_without_a_light_is_for_the_driver_to_end(self):
    self.assertTrue(Junction("left", v=0.0, start=3.0).run(2.0).hold)
    self.assertFalse(Junction("", v=0.0, start=3.0).run(2.0).hold)
    self.assertFalse(Junction("left", v=0.0, start=3.0).run(2.0, lead_m=6.0).hold)  # in a queue

  def test_slows_for_a_car_that_crosses_our_straight_road(self):
    for side in (-1.0, 1.0):
      with self.subTest(side=side):
        j = Junction(v=8.0, start=40.0)
        j.run(4.0, [lambda t, side=side: (2.0, side * (22.0 - 5.0 * t))])
        self.assertLess(min(j.accels), -1.0)

  def test_straight_on_past_everybody_else(self):
    for name, other in (("oncoming", oncoming(40.0, 14.0)), ("waits at the side", lambda t: (2.0, 6.0)), ("through in time", lambda t: (2.0, -8.0 + 9.0 * t)),
                        ("drives ahead", lambda t: (-20.0 + 8.0 * t, 0.3)), ("changes lanes", lambda t: (-20.0 + 8.0 * t, LANE_M - 1.0 * t))):
      with self.subTest(name):
        self.assertEqual(min(Junction(v=8.0, start=40.0).run(4.0, [other]).accels), 0.0)

  def test_does_nothing_without_the_detector(self):
    rule = CrossingTraffic()
    for msg in (None, custom.HelioraObjectTracks.new_message(available=False)):
      for _ in range(40):
        self.assertEqual(rule.update(msg, 0.0, 0.0, 0.0, *turn_path("left", 3.0), turn="left"), (math.inf, False))

  def test_survives_bad_model_output(self):
    rule, nan = CrossingTraffic(), float("nan")
    msg = custom.HelioraObjectTracks.new_message(available=True, tracks=[track(1, 20.0, -3.0)])
    for path in (([nan] * 33, [nan] * 33), ([], []), ([0.0] * 33, [0.0] * 33)):
      self.assertEqual(rule.update(msg, 0.0, 5.0, nan, *path, turn="left"), (math.inf, False))

  def test_lets_go_when_not_engaged(self):
    j = Junction("left").run(8.0, [oncoming(70.0, 11.0)])
    self.assertTrue(j.hold)
    j.step(engaged=False)
    self.assertFalse(j.hold)

  def test_keeps_up_with_the_planner(self):
    j = Junction("left")
    others = [oncoming(20.0 + 5.0 * i, 9.0, -LANE_M * (1 + i % 3)) for i in range(20)]
    j.run(1.0, others)
    start = time.process_time()
    j.run(1.0, others)
    self.assertLess((time.process_time() - start) / 20, 0.05)


if __name__ == "__main__":
  unittest.main()
