import math
import unittest
from types import SimpleNamespace

import numpy as np

from openpilot.common.realtime import DT_MDL
from openpilot.selfdrive.controls.lib.heliora_detector.yolox import INPUT_SIZE, Detection
from openpilot.selfdrive.controls.plannerd import new_bumps
from openpilot.selfdrive.heliora.bumpd import make_message
from openpilot.selfdrive.heliora.speed_bump_vision import (
  FRAMES_PER_RUN, MODEL_PATH, REFERENCE_FOCAL_PX, ROWS_ABOVE_HORIZON, BumpNet,
  SeenBump, crop_road, locate,
)
from openpilot.selfdrive.heliora.speed_bumps import BUMP_SPEED, FALSE_ALARM_PAUSE_M, SURE_DECEL, SpeedBumpPlanner
from openpilot.selfdrive.test.driving_chain import KPH, Drive, FakeSM


def bump(distance, y=0.0, prob=0.8):
  return SeenBump(distance, y - 2.0, y + 2.0, prob)


DELAY = 5  # model runs of 50 ms between a camera frame and its result


def approach(see, kph=40, seconds=12.0, gas=lambda t: False):
  """Drive with only the bump planner. ``see(t, s)`` returns the detections of one camera frame, which arrive late."""
  planner = SpeedBumpPlanner(DT_MDL)
  s, v, a = 0.0, kph * KPH, 0.0
  log, frames = [], []
  for i in range(round(seconds / DT_MDL)):
    t = i * DT_MDL
    frames.append(see(t, s) if i % FRAMES_PER_RUN == 0 else None)
    seen = frames[i - DELAY] if i >= DELAY else None
    limit = planner.update(v, a, seen, age=DELAY * DT_MDL, gas_pressed=gas(t))
    a_new = min(limit, float(np.clip(kph * KPH - v, -0.5, 1.0)))
    log.append(SimpleNamespace(t=t, s=s, v=v, a=a_new, jerk=(a_new - a) / DT_MDL))
    a = a_new
    v = max(0.0, v + a * DT_MDL)
    s += v * DT_MDL
  return log


def real_bump(at, reach=38.0):
  return lambda _t, s: [bump(at - s)] if 4.0 < at - s < reach else []


class TestSpeedBumps(unittest.TestCase):
  def test_slows_before_the_bump_and_speeds_up_after(self):
    log = approach(real_bump(80.0, reach=55.0), kph=40, seconds=25.0)
    at_bump = next(p.v for p in log if p.s >= 80.0)
    self.assertLess(at_bump, BUMP_SPEED + 0.6)
    self.assertGreater(log[-1].v, 38 * KPH)
    self.assertGreater(min(p.v for p in log), BUMP_SPEED - 1.0)
    self.assertGreaterEqual(min(p.a for p in log), -SURE_DECEL)
    self.assertLess(max(abs(p.jerk) for p in log[1:]), 2.6)

  def test_missed_frames_do_not_stop_the_slowdown(self):
    rng = np.random.default_rng(0)
    see = real_bump(80.0, reach=55.0)
    log = approach(lambda t, s: see(t, s) if rng.random() > 0.35 else [], kph=40)
    self.assertLess(next(p.v for p in log if p.s >= 80.0), 28 * KPH)

  def test_false_detections_do_not_brake(self):
    rng = np.random.default_rng(1)
    cases = {
      "flicker": lambda t, s: [bump(rng.uniform(8.0, 35.0))] if rng.random() < 0.3 else [],
      "single frame": lambda t, s: [bump(20.0)] if t < 0.05 else [],
      "moves with the car": lambda t, s: [bump(18.0)],
      "beside the lane": lambda t, s: [bump(60.0 - s, y=3.0)] if 4.0 < 60.0 - s < 38.0 else [],
      "unsure": lambda t, s: [bump(60.0 - s, prob=0.4)] if 4.0 < 60.0 - s < 38.0 else [],
    }
    for name, see in cases.items():
      with self.subTest(name):
        self.assertGreaterEqual(min(p.a for p in approach(see)), -1e-6)

  def test_fast_road_is_ignored(self):
    self.assertGreaterEqual(min(p.a for p in approach(real_bump(100.0, 60.0), kph=100)), -1e-6)

  def test_false_bump_that_vanishes_is_let_go_smoothly(self):
    log = approach(lambda _t, s: [bump(80.0 - s)] if 18.0 < 80.0 - s < 38.0 else [], kph=50)
    self.assertLess(min(p.a for p in log), -0.5)
    self.assertGreaterEqual(min(p.a for p in log), -SURE_DECEL)
    self.assertGreater(min(p.v for p in log), BUMP_SPEED)
    self.assertLess(max(abs(p.jerk) for p in log[1:]), 2.6)

  def test_repeated_false_bumps_are_ignored_for_a_while(self):
    see = lambda _t, s: [bump(60.0 - s % 60.0)] if 18.0 < 60.0 - s % 60.0 < 38.0 else []  # noqa: E731
    log = approach(see, kph=50, seconds=60.0)
    braking = [p.s for p in log if p.a < -0.6]
    longest_rest = max(np.diff(braking))
    self.assertGreater(longest_rest, FALSE_ALARM_PAUSE_M - 60.0)

  def test_accelerator_overrides(self):
    log = approach(real_bump(80.0), kph=40, seconds=8.0, gas=lambda t: 5.3 < t < 5.8)
    self.assertLess(min(p.a for p in log if p.t < 5.3), -0.5)
    self.assertGreaterEqual(min(p.a for p in log if p.t > 5.4), -1e-6)

  def test_follows_the_curve(self):
    x = np.linspace(0.0, 100.0, 33)
    path = (x, 0.004 * x ** 2)  # 4 m to the right at 32 m
    for y_at, brakes in ((lambda d: 0.004 * d ** 2, True), (lambda d: -0.004 * d ** 2 - 2.0, False)):
      planner, s, limits = SpeedBumpPlanner(DT_MDL), 0.0, []
      for _ in range(60):
        distance = 38.0 - s
        limits.append(planner.update(10.0, 0.0, [bump(distance, y_at(distance))], path=path))
        s += 10.0 * DT_MDL
      self.assertEqual(math.isfinite(min(limits)), brakes)

  def test_old_results_are_ignored(self):
    planner = SpeedBumpPlanner(DT_MDL)
    limits = [planner.update(10.0, 0.0, [bump(38.0 - 0.5 * i)], age=1.0) for i in range(60)]
    self.assertEqual(min(limits), math.inf)


class TestVision(unittest.TestCase):
  def test_box_to_road_position(self):
    # The near edge of a bump 25 m ahead, seen from 1.22 m up
    below = REFERENCE_FOCAL_PX * 1.22 / 25.0
    half = REFERENCE_FOCAL_PX * 1.75 / 25.0
    horizon, corner = (672.0, 380.0), (672.0 - INPUT_SIZE / 2, 380.0 - ROWS_ABOVE_HORIZON)
    box = (INPUT_SIZE / 2 - half, ROWS_ABOVE_HORIZON, INPUT_SIZE / 2 + half, ROWS_ABOVE_HORIZON + below)
    above = (100.0, 10.0, 300.0, 90.0)
    found, = locate([Detection("", 0.9, box), Detection("", 0.9, above)], corner, 1.0, horizon, REFERENCE_FOCAL_PX, 1.22)
    self.assertAlmostEqual(found.distance, 25.0, places=3)
    self.assertAlmostEqual(found.y_left, -1.75, places=3)
    self.assertAlmostEqual(found.y_right, 1.75, places=3)

  def test_crop_is_centered_on_the_horizon(self):
    width, height, stride = 1344, 760, 1408
    y = np.zeros((height, stride), np.uint8)
    y[400, 700] = 200
    uv = np.full((height // 2, stride), 128, np.uint8)
    buf = SimpleNamespace(data=np.concatenate([y.ravel(), uv.ravel()]).tobytes(), width=width, height=height, stride=stride, uv_offset=y.size)
    crop, corner, step = crop_road(buf, (700.0, 400.0), REFERENCE_FOCAL_PX)
    self.assertEqual(crop.shape, (INPUT_SIZE, INPUT_SIZE, 3))
    self.assertEqual(step, 1.0)
    self.assertEqual(corner, (700.0 - INPUT_SIZE / 2, 400.0 - ROWS_ABOVE_HORIZON))
    np.testing.assert_array_equal(crop[ROWS_ABOVE_HORIZON, INPUT_SIZE // 2], [200, 200, 200])
    np.testing.assert_array_equal(crop[-1, 0], [0, 0, 0])
    np.testing.assert_array_equal(crop_road(buf, (700.0, 700.0), REFERENCE_FOCAL_PX)[0][-1, 0], [114, 114, 114])  # below the frame

    # The wider cut for training images shows the same road pixels around the model's view.
    wide, wide_corner, _ = crop_road(buf, (700.0, 400.0), REFERENCE_FOCAL_PX, (1100, 560), 180)
    assert wide.shape == (560, 1100, 3)
    dx, dy = round(corner[0] - wide_corner[0]), round(corner[1] - wide_corner[1])
    np.testing.assert_array_equal(wide[dy:dy + crop.shape[0], dx:dx + crop.shape[1]], crop)

  @unittest.skipIf(MODEL_PATH.exists(), "a trained model is installed")
  def test_no_model_means_no_detections(self):
    net = BumpNet()
    self.assertFalse(net.available)
    self.assertEqual(net.infer(np.zeros((INPUT_SIZE, INPUT_SIZE, 3), np.uint8)), [])


class TestPlannerInput(unittest.TestCase):
  def _sm(self, msg, updated=True):
    sm = FakeSM(helioraSpeedBumps=msg.helioraSpeedBumps)
    sm.updated["helioraSpeedBumps"] = updated
    sm.logMonoTime["modelV2"] = 1_200_000_000
    return sm

  def test_message_round_trip(self):
    seen = [bump(20.0)]
    bumps, age = new_bumps(self._sm(make_message(seen, sof=1_000_000_000)))
    self.assertAlmostEqual(age, 0.2)
    assert bumps is not None
    np.testing.assert_allclose([bumps[0].distance, bumps[0].y_left, bumps[0].y_right, bumps[0].prob], [20.0, -2.0, 2.0, 0.8], rtol=1e-6)

  def test_missing_detector_is_not_an_empty_road(self):
    self.assertIsNone(new_bumps(self._sm(make_message(None, "no model")))[0])
    self.assertIsNone(new_bumps(self._sm(make_message([bump(20.0)]), updated=False))[0])

  def test_car_planner_slows_and_only_lowers(self):
    def run(at, model_accel=None):
      drive = Drive(40)
      for i in range(240):
        distance = at - drive.x if at is not None else 0.0
        drive.planner.seen_bumps = [bump(distance)] if i % 2 == 0 and 4.0 < distance < 55.0 else None
        drive.step(model_accel=model_accel)
        if at is not None and drive.x >= at:
          break
      return drive
    self.assertLess(run(80.0).v, 22 * KPH)
    self.assertGreaterEqual(run(80.0).hardest, -SURE_DECEL - 0.01)
    self.assertGreater(run(None).v, 39 * KPH)
    # The model brakes harder than a bump may: the model wins.
    self.assertLess(run(80.0, model_accel=-3.0).hardest, -2.9)


if __name__ == "__main__":
  unittest.main()
