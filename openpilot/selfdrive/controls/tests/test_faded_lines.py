import unittest
from types import SimpleNamespace

import numpy as np

from openpilot.cereal import log
from openpilot.selfdrive.controls.controlsd import SHIFT_SETTLE_TIME, Controls
from openpilot.selfdrive.controls.lib.faded_lines import MAX_LAT_ACCEL, FadedLines, LeadTrail

DT = 0.01
SPEED = 20.0
XS = np.linspace(0.0, 192.0, 33)


def model(line_prob=0.05, path=0.0, center=0.0, edge=3.0, edge_std=0.2, lead=None, v=SPEED):
  """A straight road, y right. The path starts at the car and reaches its offset within 10 m."""
  msg = log.ModelDataV2.new_message()
  msg.position.x = XS.tolist()
  msg.position.y = np.interp(XS, [0.0, 10.0], [0.0, path]).tolist()
  msg.laneLineProbs = [line_prob] * 4
  for line, y in zip(msg.init("laneLines", 4), (-5.4, -1.8, 1.8, 5.4), strict=True):
    line.x, line.y = XS.tolist(), [center + y] * 33
  for line, y in zip(msg.init("roadEdges", 2), (-8.0, edge), strict=True):
    line.x, line.y = XS.tolist(), [y] * 33
  msg.roadEdgeStds = [2.0, edge_std]
  leads = msg.init("leadsV3", 1)
  if lead is not None:
    leads[0].prob, leads[0].x, leads[0].y = 0.95, [lead[0]], [lead[1]]
  return msg.as_reader()


def run(faded, msg, seconds, v=SPEED, curvature=0.0, allowed=True):
  """Lateral accel of the correction, positive to the right."""
  out = 0.0
  for i in range(round(seconds / DT)):
    out = (faded.update(msg, i % 5 == 0, curvature, 0.0, v, allowed) - curvature) * v ** 2
  return out


class TestFadedLines(unittest.TestCase):
  def setUp(self):
    self.faded = FadedLines(DT)

  def test_clear_lines_leave_the_model_alone(self):
    run(self.faded, model(line_prob=0.9), 3.0)
    self.assertEqual(run(self.faded, model(line_prob=0.9, path=0.6, edge=2.4), 1.0), 0.0)

  def test_one_clear_line_is_enough(self):
    run(self.faded, model(line_prob=0.9), 3.0)
    msg = model(path=0.0, edge=2.4).as_builder()
    msg.laneLineProbs = [0.0, 0.9, 0.0, 0.0]
    self.assertEqual(run(self.faded, msg.as_reader(), 1.0), 0.0)

  def test_steers_back_to_the_learned_distance_from_the_edge(self):
    for moved in (0.6, -0.6):  # car and path are too far right, then too far left
      with self.subTest(moved=moved):
        self.faded.reset()
        run(self.faded, model(line_prob=0.9), 3.0)
        correction = run(self.faded, model(edge=3.0 - moved), 1.0)
        self.assertLess(correction * np.sign(moved), -0.2)
        self.assertLessEqual(abs(correction), MAX_LAT_ACCEL)

  def test_learns_the_lane_center_and_not_the_path(self):
    run(self.faded, model(line_prob=0.9, center=0.4, path=0.4), 5.0)
    self.assertGreater(run(self.faded, model(), 1.0), 0.1)

  def test_no_push_once_the_car_is_back(self):
    run(self.faded, model(line_prob=0.9), 3.0)
    self.assertAlmostEqual(run(self.faded, model(path=0.6), 1.0), 0.0)

  def test_model_wins_in_the_end(self):
    run(self.faded, model(line_prob=0.9), 3.0)
    self.assertAlmostEqual(run(self.faded, model(edge=2.4), 25.0), 0.0, places=2)

  def test_small_errors_are_ignored(self):
    run(self.faded, model(line_prob=0.9), 3.0)
    self.assertEqual(run(self.faded, model(edge=2.9), 1.0), 0.0)

  def test_never_seen_lines_give_no_jump(self):
    self.assertEqual(run(self.faded, model(edge=2.4), 2.0), 0.0)

  def test_unsure_or_far_edge_is_ignored(self):
    for edge, std in ((2.4, 0.5), (7.5, 0.2)):
      with self.subTest(edge=edge, std=std):
        self.faded.reset()
        run(self.faded, model(line_prob=0.9, edge=edge + 0.6, edge_std=std), 3.0)
        self.assertEqual(run(self.faded, model(edge=edge, edge_std=std), 1.0), 0.0)

  def test_edge_that_opens_is_dropped(self):
    run(self.faded, model(line_prob=0.9), 3.0)
    self.assertAlmostEqual(run(self.faded, model(edge=4.5), 2.0), 0.0)

  def test_follows_the_trail_of_the_lead(self):
    for i in range(400):
      self.faded.update(model(line_prob=0.9, edge_std=2.0, lead=(40.0, 0.0)), i % 5 == 0, 0.0, 0.0, SPEED, True)
    self.faded.trail.points[:, 1] += 0.6
    self.assertGreater(run(self.faded, model(edge_std=2.0, lead=(40.0, 0.6)), 1.0), 0.2)

  def test_lead_changing_lane_barely_pulls(self):
    for i in range(400):
      self.faded.update(model(line_prob=0.9, edge_std=2.0, lead=(40.0, 0.0)), i % 5 == 0, 0.0, 0.0, SPEED, True)
    worst = 0.0
    for i in range(800):
      y = 3.6 * min(1.0, i / 400)
      worst = max(worst, abs(self.faded.update(model(edge_std=2.0, lead=(40.0, y)), i % 5 == 0, 0.0, 0.0, SPEED, True)) * SPEED ** 2)
    self.assertLess(worst, 0.2)  # m/s^2

  def test_disagreeing_references_cancel(self):
    for i in range(400):
      self.faded.update(model(line_prob=0.9, lead=(40.0, 0.0)), i % 5 == 0, 0.0, 0.0, SPEED, True)
    self.faded.trail.points[:, 1] += 0.5
    self.assertAlmostEqual(run(self.faded, model(edge=2.5, lead=(40.0, 0.5)), 1.0), 0.0)

  def test_off_when_not_allowed_slow_or_turning(self):
    for kwargs in ({"allowed": False}, {"v": 4.0}, {"curvature": 0.03}):
      with self.subTest(**kwargs):
        self.faded.reset()
        run(self.faded, model(line_prob=0.9), 3.0)
        self.assertEqual(run(self.faded, model(edge=2.4), 1.0, **kwargs), 0.0)

  def test_empty_model(self):
    self.assertEqual(run(self.faded, log.ModelDataV2.new_message().as_reader(), 0.5), 0.0)

  def test_correction_is_smooth(self):
    run(self.faded, model(line_prob=0.9), 3.0)
    accels = [self.faded.update(model(edge=2.2), i % 5 == 0, 0.0, 0.0, SPEED, True) * SPEED ** 2 for i in range(200)]
    self.assertLess(np.max(np.abs(np.diff(accels))) / DT, 1.5)  # m/s^3


class TestLeadTrail(unittest.TestCase):
  def test_trail_stays_on_a_curve(self):
    """Both cars drive the same circle, so the trail has to pass under our car."""
    trail, radius, gap = LeadTrail(), 300.0, 30.0
    lead = SimpleNamespace(prob=0.9, x=[radius * np.sin(gap / radius)], y=[radius * (1.0 - np.cos(gap / radius))])
    for _ in range(100):
      for _ in range(5):
        trail.advance(SPEED * DT, 1.0 / radius)
      trail.add([lead])
    for x in (0.0, 5.0, 15.0):
      position = trail.position_at(x)
      assert position is not None
      self.assertAlmostEqual(position, x ** 2 / (2.0 * radius), delta=0.05)


class TestAllowed(unittest.TestCase):
  def controls(self, multicam=None, maneuver=None):
    sm = {"helioraMultiCamState": multicam or SimpleNamespace(), "navInstruction": SimpleNamespace(maneuverDistance=maneuver or 0.0)}

    class FakeSubMaster(dict):
      alive = {"navInstruction": maneuver is not None}
      valid = {"navInstruction": maneuver is not None}

    return SimpleNamespace(sm=FakeSubMaster(sm), since_shift=SHIFT_SETTLE_TIME)

  def allowed(self, controls, blindspot=False):
    CS = SimpleNamespace(leftBlindspot=blindspot, rightBlindspot=False, vEgo=SPEED)
    return Controls.faded_lines_allowed(controls, CS)

  def test_waits_after_an_in_lane_shift(self):
    controls = self.controls(SimpleNamespace(lateralShiftM=0.3))
    self.assertFalse(self.allowed(controls))
    controls.sm["helioraMultiCamState"] = SimpleNamespace(lateralShiftM=0.0)
    results = [self.allowed(controls) for _ in range(round(SHIFT_SETTLE_TIME / DT) + 2)]
    self.assertFalse(results[-10])
    self.assertTrue(results[-1])

  def test_blind_spot_counts_until_the_shift_is_published(self):
    self.assertFalse(self.allowed(self.controls(), blindspot=True))
    self.assertTrue(self.allowed(self.controls(SimpleNamespace(lateralShiftM=0.0)), blindspot=True))

  def test_map_only_turns_it_off_near_a_maneuver(self):
    self.assertTrue(self.allowed(self.controls()))
    self.assertTrue(self.allowed(self.controls(maneuver=500.0)))
    self.assertFalse(self.allowed(self.controls(maneuver=60.0)))


if __name__ == "__main__":
  unittest.main()
