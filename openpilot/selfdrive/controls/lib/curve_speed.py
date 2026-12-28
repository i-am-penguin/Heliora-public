import numpy as np

from openpilot.common.constants import ACCELERATION_DUE_TO_GRAVITY

MAX_LAT_ACCEL = 2.4
MAX_ACCEL_OFFSET = 0.5
MAX_OFFSET_JERK = 0.5
LOOKAHEAD_TIME = 6.0

# A curve that 0.5 m/s^2 cannot slow the car for in time gets as much braking as the distance needs
MAX_CURVE_DECEL = 2.0
MAX_CURVE_JERK = 1.5
CURVE_DELAY = 0.5  # s, time for the offset and the brakes to build up
MIN_CURVE_DISTANCE = 5.0  # m

# Heliora UAE conservative tuning (used only when HelioraUAECurveSlowdown is enabled)
CURVE_MAX_LAT_ACCEL_UAE = 2.3
CURVE_LOOKAHEAD_UAE = 7.0


class CurveSpeed:
  def __init__(self, dt):
    self.dt = dt
    self.accel_offset = 0.0

  def reset(self):
    self.accel_offset = 0.0

  def update(self, model, roll, conservative=False):
    # Heliora UAE: optional conservative tuning (lower lateral-accel threshold, longer lookahead)
    max_lat_accel = CURVE_MAX_LAT_ACCEL_UAE if conservative else MAX_LAT_ACCEL
    lookahead = CURVE_LOOKAHEAD_UAE if conservative else LOOKAHEAD_TIME

    t = np.array(model.position.t)
    n = min(len(t), len(model.velocity.x), len(model.orientationRate.z))
    t, v, yaw_rate = t[:n], np.array(model.velocity.x)[:n], np.array(model.orientationRate.z)[:n]
    # lat_accel = v * yaw_rate - ACCELERATION_DUE_TO_GRAVITY * (roll + predicted_roll)
    lat_accel = np.abs(v * yaw_rate - ACCELERATION_DUE_TO_GRAVITY * roll)
    too_fast = (t < lookahead) & (lat_accel >= max_lat_accel)

    target, max_jerk = 0.0, MAX_OFFSET_JERK
    if too_fast.any():
      decel = min(self._missing_decel(t, v, lat_accel, too_fast, max_lat_accel), MAX_CURVE_DECEL)
      target = -max(MAX_ACCEL_OFFSET, decel)
    if min(target, self.accel_offset) < -MAX_ACCEL_OFFSET:
      max_jerk = MAX_CURVE_JERK
    max_step = max_jerk * self.dt
    self.accel_offset = float(np.clip(target, self.accel_offset - max_step, self.accel_offset + max_step))
    return self.accel_offset

  @staticmethod
  def _missing_decel(t, v, lat_accel, too_fast, max_lat_accel):
    """Braking needed on top of the model's own plan to enter every curve ahead at a safe speed."""
    # One noisy point must not brake the car, so a curve has to cover two neighbouring points
    neighbour = np.zeros_like(too_fast)
    neighbour[1:] |= too_fast[:-1]
    neighbour[:-1] |= too_fast[1:]
    curve = too_fast & neighbour
    if not curve.any():
      return 0.0
    distance = np.concatenate(([0.0], np.cumsum(np.diff(t) * (v[1:] + v[:-1]) / 2)))
    usable = np.maximum(distance - v[0] * CURVE_DELAY, MIN_CURVE_DISTANCE)
    v_safe_sq = v ** 2 * max_lat_accel / np.maximum(lat_accel, max_lat_accel)
    # Both speeds are at the same point, so this is what the model's plan leaves undone
    missing = (v ** 2 - v_safe_sq) / (2 * usable)
    return float(missing[curve].max())
