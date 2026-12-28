"""Bounds steering rate, lateral jerk and lag through the real limiter, angle controller and Tesla car controller.

The recorded drive is the highway part of the public Tesla segment used by process replay. The controlsd
steering diffs against stock are all in it.
"""
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from opendbc.car.structs import car
from opendbc.car.tesla.carcontroller import CarController
from opendbc.car.tesla.interface import CarInterface
from opendbc.car.tesla.values import CAR, DBC
from opendbc.car.vehicle_model import VehicleModel
from openpilot.cereal import log
from openpilot.common.parameterized import parameterized
from openpilot.common.realtime import DT_CTRL
from openpilot.common.test import OpenpilotTestCase
from openpilot.selfdrive.controls.lib.drive_helpers import MAX_LATERAL_JERK, clip_curvature
from openpilot.selfdrive.controls.lib.latcontrol_angle import LatControlAngle

DRIVE = Path(__file__).parent / "data" / "highway_curvature.json"
MODEL_FRAMES = 5            # the model publishes every fifth control frame
HIGHWAY_SPEED = 20.0        # m/s
HIGHWAY_JERK = 3.6          # m/s^3, tighter than the 5.0 ISO limit
MAX_LAG_FRAMES = 4          # 40 ms, less than one model period
MAX_ANGLE_LAG_DEG = 0.25
MAX_STEER_RATE = 30.0       # deg/s at the wheel on the recorded highway drive
SPEEDS = [(5.0,), (12.0,), (17.9,), (18.1,), (25.0,), (33.0,), (39.0,)]


def recorded_drive():
  data = json.loads(DRIVE.read_text())
  frames = np.arange(data["frames"])
  coarse = np.arange(len(data["v_ego"])) * data["stride"]
  v_ego = np.interp(frames, coarse, data["v_ego"])
  roll = np.interp(frames, coarse, data["roll"])
  update_frames, curvatures = zip(*data["curvature_updates"], strict=True)
  target = np.array(curvatures)[np.searchsorted(update_frames, frames, side="right") - 1]
  return v_ego, roll, target


def limit(v_ego, roll, target):
  out = np.zeros_like(target)
  prev = target[0]
  for i, (v, r, k) in enumerate(zip(v_ego, roll, target, strict=True)):
    prev, _ = clip_curvature(v, prev, k, r)
    out[i] = prev
  return out


def lateral_jerk(v_ego, curvature):
  return np.abs(np.diff(curvature)) / DT_CTRL * v_ego[1:] ** 2


def reversals(values):
  steps = np.diff(values)
  signs = np.sign(steps[np.abs(steps) > 1e-9])
  return int(np.sum(signs[1:] != signs[:-1]))


def longest_run(mask):
  longest = run = 0
  for m in mask:
    run = run + 1 if m else 0
    longest = max(longest, run)
  return longest


def steering_commands(v_ego, roll, curvature):
  """Steering angles in degrees sent to the car by the angle controller and the Tesla car controller."""
  CP = CarInterface.get_non_essential_params(CAR.TESLA_MODEL_Y)
  CI = CarInterface(CP)
  VM = VehicleModel(CP)
  lateral = LatControlAngle(CP.as_reader(), CI, DT_CTRL)
  controller = CarController(DBC[CAR.TESLA_MODEL_Y], CP)
  sent = []
  angle = 0.0
  for i, (v, r, k) in enumerate(zip(v_ego, roll, curvature, strict=True)):
    CS = car.CarState.new_message(vEgo=float(v), vEgoRaw=float(v), steeringAngleDeg=angle)
    params = log.VehicleParameters.new_message(roll=float(r), steerRatio=CP.steerRatio, stiffnessFactor=1.0)
    _, desired, _ = lateral.update(True, CS, VM, params, False, float(k), False, 0.2)
    CC = car.CarControl.new_message(enabled=True, latActive=True)
    CC.actuators.steeringAngleDeg = float(desired)
    state = SimpleNamespace(out=CS, hands_on_level=0, das_control={"DAS_controlCounter": 0})
    actuators, _ = controller.update(CC.as_reader(), state, int(i * DT_CTRL * 1e9))
    angle = float(actuators.steeringAngleDeg)
    sent.append(angle)
  return np.array(sent)


class TestRecordedDrive(OpenpilotTestCase):
  @classmethod
  def setUpClass(cls):
    super().setUpClass()
    cls.v_ego, cls.roll, cls.target = recorded_drive()
    cls.limited = limit(cls.v_ego, cls.roll, cls.target)
    cls.sent = steering_commands(cls.v_ego, cls.roll, cls.limited)
    cls.unlimited = steering_commands(cls.v_ego, cls.roll, cls.target)

  def test_lateral_jerk(self):
    jerk = lateral_jerk(self.v_ego, self.limited)
    assert jerk.max() <= MAX_LATERAL_JERK * 1.01
    assert jerk[self.v_ego[1:] > HIGHWAY_SPEED].max() <= HIGHWAY_JERK

  def test_limiter_only_delays_the_model(self):
    late = np.abs(self.limited - self.target) > 1e-9
    assert late.any(), "the drive no longer exercises the limiter"
    assert longest_run(late) <= MAX_LAG_FRAMES < MODEL_FRAMES
    previous = np.concatenate(([self.target[0]], self.limited[:-1]))
    low, high = np.minimum(previous, self.target), np.maximum(previous, self.target)
    assert np.all((self.limited >= low - 1e-9) & (self.limited <= high + 1e-9)), "the limiter overshot the model"

  def test_no_added_oscillation(self):
    assert reversals(self.limited) <= reversals(self.target)

  def test_steering_angle_stays_close_to_the_model(self):
    assert np.abs(self.sent - self.unlimited).max() <= MAX_ANGLE_LAG_DEG

  def test_steering_rate_sent_to_the_car(self):
    settled = self.sent[100:]
    assert np.abs(np.diff(settled)).max() / (2 * DT_CTRL) <= MAX_STEER_RATE  # sent every second frame


class TestLimiterShapes(OpenpilotTestCase):
  """Curvatures are given as lateral acceleration, so each speed is stressed alike."""

  def run_shape(self, v, accel):
    v_ego = np.full(len(accel), v)
    target = np.asarray(accel) / v ** 2
    return v_ego, target, limit(v_ego, np.zeros(len(accel)), target)

  @parameterized.expand(SPEEDS)
  def test_step_settles_without_overshoot(self, v):
    accel = np.concatenate((np.zeros(20), np.full(200, 2.0)))
    v_ego, target, out = self.run_shape(v, accel)
    assert lateral_jerk(v_ego, out).max() <= MAX_LATERAL_JERK * 1.01
    assert np.all(np.diff(out) >= -1e-12)
    assert out.max() <= target.max() + 1e-12
    assert np.argmax(out >= target.max() - 1e-9) - 20 <= 0.65 / DT_CTRL

  @parameterized.expand(SPEEDS)
  def test_s_curve_is_tracked_without_lag(self, v):
    # 2 m/s^2 each way over 6 s, updated at the model rate: peak jerk 2.1 m/s^3
    t = (np.arange(1200) // MODEL_FRAMES) * MODEL_FRAMES * DT_CTRL
    _, target, out = self.run_shape(v, 2.0 * np.sin(2 * np.pi * t / 6.0))
    late = np.abs(out - target) > 1e-9
    assert longest_run(late) <= MAX_LAG_FRAMES
    assert reversals(out) == reversals(target)

  @parameterized.expand(SPEEDS)
  def test_flickering_model_is_not_amplified(self, v):
    accel = np.where((np.arange(400) // MODEL_FRAMES) % 2, 1.0, -1.0)
    v_ego, target, out = self.run_shape(v, accel)
    assert lateral_jerk(v_ego, out).max() <= MAX_LATERAL_JERK * 1.01
    assert np.ptp(out[100:]) <= 0.3 * np.ptp(target)
