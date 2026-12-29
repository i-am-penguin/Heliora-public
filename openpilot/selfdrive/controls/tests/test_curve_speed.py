from types import SimpleNamespace

import numpy as np

from openpilot.common.parameterized import parameterized
from openpilot.common.realtime import DT_MDL
from openpilot.common.test import OpenpilotTestCase
from openpilot.selfdrive.controls.lib.curve_speed import MAX_ACCEL_OFFSET, MAX_CURVE_DECEL, MAX_CURVE_JERK, MAX_LAT_ACCEL, CurveSpeed
from openpilot.selfdrive.modeld.constants import ModelConstants

T_IDXS = np.array(ModelConstants.T_IDXS)


def model(speeds, yaw_rates):
  return SimpleNamespace(position=SimpleNamespace(t=T_IDXS.tolist()), velocity=SimpleNamespace(x=list(speeds)),
                         orientationRate=SimpleNamespace(z=list(yaw_rates)))


def road_ahead(v_ego, curve_start, curvature):
  return model(np.full(len(T_IDXS), v_ego), np.where(v_ego * T_IDXS >= curve_start, curvature * v_ego, 0.0))


def drive_into_curve(v_ego, curve_start, curvature, seconds=12.0):
  """Drives with the curve offset as the only acceleration. Returns the speed at the curve and the offsets."""
  curve_speed = CurveSpeed(DT_MDL)
  position, entry_speed, offsets = 0.0, None, []
  for _ in range(int(seconds / DT_MDL)):
    offset = curve_speed.update(road_ahead(v_ego, curve_start - position, curvature), 0.0)
    offsets.append(offset)
    v_ego += offset * DT_MDL
    position += v_ego * DT_MDL
    if entry_speed is None and position >= curve_start:
      entry_speed = v_ego
  return entry_speed, np.array(offsets)


class TestCurveSpeed(OpenpilotTestCase):
  @parameterized.expand([(33.0, 1 / 250), (28.0, 1 / 150), (22.0, 1 / 90), (33.0, -1 / 250)])
  def test_reaches_a_safe_speed_before_a_tight_curve(self, v_ego, curvature):
    entry_speed, offsets = drive_into_curve(v_ego, 7.0 * v_ego, curvature)
    assert entry_speed ** 2 * abs(curvature) <= MAX_LAT_ACCEL * 1.05
    assert offsets.min() >= -MAX_CURVE_DECEL
    assert np.abs(np.diff(offsets)).max() <= MAX_CURVE_JERK * DT_MDL + 1e-9

  def test_mild_curve_keeps_the_small_offset(self):
    v_ego = 30.0
    _, offsets = drive_into_curve(v_ego, 7.0 * v_ego, 2.5 / v_ego ** 2)
    assert -MAX_ACCEL_OFFSET - 1e-9 <= offsets.min() < -0.1

  def test_safe_curve_is_ignored(self):
    v_ego = 30.0
    _, offsets = drive_into_curve(v_ego, 7.0 * v_ego, 2.2 / v_ego ** 2)
    assert np.all(offsets == 0.0)

  def test_one_noisy_point_does_not_brake_hard(self):
    v_ego = 30.0
    yaw_rates = np.zeros(len(T_IDXS))
    yaw_rates[12] = 0.5
    curve_speed = CurveSpeed(DT_MDL)
    offsets = [curve_speed.update(model(np.full(len(T_IDXS), v_ego), yaw_rates), 0.0) for _ in range(100)]
    assert min(offsets) >= -MAX_ACCEL_OFFSET

  def test_leaves_the_braking_to_a_model_that_already_slows(self):
    v_ego, curvature = 30.0, 1 / 150
    speeds = np.maximum(v_ego - 2.0 * T_IDXS, np.sqrt(MAX_LAT_ACCEL / curvature) * 0.98)
    yaw_rates = np.where(speeds <= speeds.min(), curvature * speeds, 0.0)
    curve_speed = CurveSpeed(DT_MDL)
    assert all(curve_speed.update(model(speeds, yaw_rates), 0.0) == 0.0 for _ in range(50))

  def test_banked_road_is_not_a_curve(self):
    curve_speed = CurveSpeed(DT_MDL)
    v_ego, roll = 30.0, 0.05
    yaw_rates = np.full(len(T_IDXS), 9.81 * roll / v_ego)
    assert curve_speed.update(model(np.full(len(T_IDXS), v_ego), yaw_rates), roll) == 0.0

  def test_releases_after_the_curve_and_on_empty_plans(self):
    curve_speed = CurveSpeed(DT_MDL)
    for _ in range(60):
      curve_speed.update(road_ahead(33.0, 60.0, 1 / 120), 0.0)
    assert curve_speed.accel_offset < -MAX_ACCEL_OFFSET
    for _ in range(100):
      curve_speed.update(model([], []), 0.0)
    assert curve_speed.accel_offset == 0.0
