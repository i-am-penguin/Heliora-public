"""Notices when the car is losing track of the road, so the driver hears about it before it becomes a fault.

It only reads what modelV2 already publishes and only raises alerts. It never changes steering or braking, never
disengages, and never holds back a fault. Missing lane lines alone are not a reason to alert: the car is unsure
when the lines, both road edges and the model's own path are all unclear.
"""
from enum import IntEnum

import numpy as np

from openpilot.common.constants import CV

# Checked on 18 minutes of comma's public test drives, see tools/heliora_sim/handover_eval.py --logs
MIN_LINE_PROB = 0.3
MAX_EDGE_STD = 0.7  # m
MAX_PATH_STD = 0.5  # m, at PATH_TIME
PATH_TIME = 2.0  # s ahead
MIN_SPEED = 40 * CV.KPH_TO_MS  # below this, junctions and car parks without markings are normal
UNSURE_TIME = 1.0  # s unclear before the first alert
TAKE_OVER_TIME = 3.0  # s unclear before the stronger alert
CURVE_TAKE_OVER_TIME = 1.5  # the same, while the car is turning
CURVE_LAT_ACCEL = 1.0  # m/s^2
CLEAR_TIME = 1.0  # s clear before the alert goes away

STALL_TIME = 0.2  # s without a model frame. selfdrived starts the 3 s handover at 0.5 s
# One dropped frame reads 0.5%, and above 1% selfdrived starts the 3 s handover
FRAME_DROP_PERC = 0.7


class RoadView(IntEnum):
  clear = 0
  unsure = 1
  take_over = 2


def road_unclear(model) -> bool:
  """Whether nothing in this model frame says well where the lane is."""
  probs, edges = model.laneLineProbs, model.roadEdgeStds
  times, stds = model.position.t, model.position.yStd
  if len(probs) < 4 or len(edges) < 2 or not len(stds) or len(stds) != len(times):
    return False  # not a frame from the driving model
  path_std = float(np.interp(PATH_TIME, times, stds))
  # written so that NaN counts as unclear
  lines_seen = max(probs[1], probs[2]) >= MIN_LINE_PROB
  edge_seen = min(edges[0], edges[1]) <= MAX_EDGE_STD
  path_sure = path_std <= MAX_PATH_STD
  return not (lines_seen or edge_seen or path_sure)


class DrivingConfidence:
  def __init__(self, dt: float):
    self.dt = dt
    self.reset()

  def reset(self) -> None:
    self.road = RoadView.clear
    self.camera_unstable = False
    self._unclear = False
    self._unclear_s = 0.0
    self._clear_s = 0.0

  def update(self, model, model_updated: bool, model_age: float, v_ego: float, active: bool) -> None:
    """Call every control step. model_age is the time in seconds since the last model frame."""
    if not active:
      self.reset()
      return

    self.camera_unstable = model_age > STALL_TIME or model.frameDropPerc > FRAME_DROP_PERC

    if model_updated:
      self._unclear = v_ego > MIN_SPEED and road_unclear(model)
    if self._unclear:
      self._unclear_s += self.dt
      self._clear_s = 0.0
    else:
      self._clear_s += self.dt
      if self._clear_s >= CLEAR_TIME or self.road == RoadView.clear:
        self._unclear_s = 0.0
        self.road = RoadView.clear

    turning = abs(model.action.desiredCurvature) * v_ego ** 2 > CURVE_LAT_ACCEL
    if self._unclear_s >= (CURVE_TAKE_OVER_TIME if turning else TAKE_OVER_TIME):
      self.road = RoadView.take_over
    elif self._unclear_s >= UNSURE_TIME:
      self.road = max(self.road, RoadView.unsure)
