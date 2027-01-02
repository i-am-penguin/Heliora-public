"""Check the driving model's lead acceleration against the lead's measured speed.

Without radar, a lead's acceleration and its path for the next 10 s are the model's prediction. When the model says that a
lead drives on or speeds up while its speed says otherwise, the planner brakes too late. radard already corrects the
prediction with radar tracks. This does the same with the speed that the camera measures, but only towards more braking.
"""
from collections import deque
from dataclasses import dataclass

import numpy as np

from openpilot.common.filter_simple import FirstOrderFilter
from openpilot.common.realtime import DT_MDL
from openpilot.selfdrive.controls.radard import KalmanParams, Track

DEADZONE = 0.35  # m/s^2, noise in the measured acceleration
MIN_AGE_T = 0.25  # s a lead must be seen before its measured acceleration counts
MAX_GONE_T = 0.5  # s a lead can be missing and still be the same one
NEW_LEAD_DIST = 8.0  # m, a larger jump is another vehicle
NEW_LEAD_SPEED = 4.0  # m/s
SLOPE_WIN = 9  # 0.40 s at 20 Hz for low-noise hard-braking detection
SLOPE_T = np.arange(SLOPE_WIN, dtype=float) * DT_MDL
SLOPE_T_CENTER = SLOPE_T - SLOPE_T.mean()
SLOPE_DENOM = float(SLOPE_T_CENTER @ SLOPE_T_CENTER)


@dataclass
class Lead:
  dRel: float
  vLead: float
  aLeadK: float
  present: bool = True


class LeadAccelCheck:
  def __init__(self, dt=DT_MDL):
    self.dt = dt
    self.kalman_params = KalmanParams(dt)
    self.too_high = FirstOrderFilter(0.0, 0.15, dt)
    self.v_hist: deque[float] = deque(maxlen=SLOPE_WIN)
    self.reset()

  def reset(self):
    self.track: Track | None = None
    self.gone_t = 0.0
    self.too_high.x = 0.0
    self.v_hist.clear()

  def update(self, lead) -> float:
    """How much the lead's predicted acceleration is too high, in m/s^2. Never negative."""
    if not lead.present:
      self.gone_t += self.dt
      if self.gone_t > MAX_GONE_T:
        self.reset()
      return self.too_high.x
    if lead.radar:  # measured already
      self.reset()
      return 0.0

    if self.track is not None:
      expected = self.track.dRel + self.track.vRel * (self.dt + self.gone_t)
      if abs(lead.dRel - expected) > max(NEW_LEAD_DIST, 0.15 * lead.dRel) or abs(lead.vLead - self.track.vLeadK) > NEW_LEAD_SPEED:
        self.reset()
    if self.track is None:
      self.track = Track(0, lead.vLead, self.kalman_params)
    self.gone_t = 0.0
    self.track.update(lead.dRel, lead.yRel, lead.vRel, lead.vLead)
    self.v_hist.append(float(lead.vLead))
    if self.track.cnt * self.dt >= MIN_AGE_T:
      a_meas = self.track.aLeadK
      if len(self.v_hist) == SLOPE_WIN and lead.vRel < -0.3:
        v_arr = np.fromiter(self.v_hist, dtype=float, count=SLOPE_WIN)
        slope = float(SLOPE_T_CENTER @ (v_arr - v_arr.mean())) / SLOPE_DENOM
        if slope < -2.2 and (v_arr[0] - v_arr[-1]) > 0.9:
          a_meas = min(a_meas, slope)
      self.too_high.update(max(0.0, lead.aLeadK - a_meas - DEADZONE))
    return self.too_high.x
