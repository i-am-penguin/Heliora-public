import numpy as np

from openpilot.common.constants import ACCELERATION_DUE_TO_GRAVITY

MAX_LAT_ACCEL = 2.4
MAX_ACCEL_OFFSET = 0.5
MAX_OFFSET_JERK = 0.5
LOOKAHEAD_TIME = 6.0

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
    target = 0.0
    for t, v, yaw_rate in zip(model.position.t, model.velocity.x, model.orientationRate.z, strict=False):
      # lat_accel = v * yaw_rate - ACCELERATION_DUE_TO_GRAVITY * (roll + predicted_roll)
      lat_accel = v * yaw_rate - ACCELERATION_DUE_TO_GRAVITY * roll
      if t < lookahead and abs(lat_accel) >= max_lat_accel:
        target = -MAX_ACCEL_OFFSET
        break
    max_step = MAX_OFFSET_JERK * self.dt
    self.accel_offset = float(np.clip(target, self.accel_offset - max_step, self.accel_offset + max_step))
    return self.accel_offset
