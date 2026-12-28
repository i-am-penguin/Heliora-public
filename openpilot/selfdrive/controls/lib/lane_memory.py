"""Holds the lane for a few seconds after the lane lines vanish, as they do over a crest.

While the lines are clear, the model's path is remembered. When they vanish, the path is followed by dead
reckoning from the measured curvature, and the model may only steer within a band around it. Only the part of the path
the model was sure of is used, because past that point a crest hides the road and the model has to guess. The band covers how far
the model normally moves from its own earlier path, then widens until the model has full control again.
"""
import numpy as np

CLEAR_LANE_PROB = 0.5
LOST_LANE_PROB = 0.3
MIN_HOLD_SPEED = 12.0  # m/s
MAX_PATH_STD = 0.25    # m, on recorded drives the path is off by under 0.3 m/s^2 in 90% of frames up to here

BAND_LAT_ACCEL = 0.5   # m/s^2, the model stays this close to its earlier path in about 99% of recorded highway frames
BAND_HOLD_TIME = 2.0   # s
BAND_OPEN_RATE = 2.0   # m/s^3
MAX_HOLD_TIME = 3.5    # s, the band is wider than the steering limits by now

PREVIEW_TIME = 0.35    # s, steering delay
TRACK_FREQ = 1.25      # rad/s
MAX_TRACK_ERROR = 0.8  # m
OFFSET_FILTER_TIME = 5.0      # s
MAX_OFFSET_LAT_ACCEL = 0.3    # m/s^2


class LaneMemory:
  def __init__(self, dt: float) -> None:
    self.dt = dt
    self.measured_offset = 0.0  # lateral accel the measured curvature reads too high, learned while the lines are clear
    self.reset()

  def reset(self) -> None:
    self.path_distance = np.zeros(0)
    self.path_curvature = np.zeros(0)
    self.travelled = 0.0
    self.heading_error = 0.0
    self.lateral_error = 0.0
    self.lost_time = 0.0

  @property
  def holding(self) -> bool:
    return self.lost_time > 0.0

  def update(self, model, model_updated: bool, model_curvature: float, measured_curvature: float, v_ego: float, allowed: bool) -> float:
    """Returns the curvature to steer. Every curvature uses the sign of the model's desiredCurvature."""
    if not allowed or v_ego < MIN_HOLD_SPEED:
      self.reset()
      return model_curvature

    lane_prob = max(model.laneLineProbs[1], model.laneLineProbs[2]) if len(model.laneLineProbs) == 4 else 0.0
    if lane_prob >= CLEAR_LANE_PROB or (lane_prob >= LOST_LANE_PROB and not self.holding):
      self.lost_time = 0.0
      if model_updated and lane_prob >= CLEAR_LANE_PROB:
        self._remember(model)
      else:
        self._advance(measured_curvature, v_ego)
      self._learn_offset(measured_curvature, v_ego)
      return model_curvature

    self._advance(measured_curvature, v_ego)
    self.lost_time += self.dt
    steer_at = self.travelled + PREVIEW_TIME * v_ego
    if self.lost_time > MAX_HOLD_TIME or not len(self.path_distance) or steer_at > self.path_distance[-1]:
      return model_curvature

    band = (BAND_LAT_ACCEL + BAND_OPEN_RATE * max(0.0, self.lost_time - BAND_HOLD_TIME)) / v_ego ** 2
    held = self._path_curvature_at(steer_at)
    held -= (TRACK_FREQ / v_ego) ** 2 * float(np.clip(self.lateral_error, -MAX_TRACK_ERROR, MAX_TRACK_ERROR))
    held -= 2.0 * TRACK_FREQ / v_ego * self.heading_error
    return float(np.clip(model_curvature, held - band, held + band))

  def _remember(self, model) -> None:
    speed = np.array(model.velocity.x)
    yaw_rate = np.array(model.orientationRate.z)
    distance = np.array(model.position.x)
    path_std = np.array(model.position.yStd)
    self.reset()
    if len(distance) and len(distance) == len(speed) == len(yaw_rate) == len(path_std) and np.all(np.diff(distance) >= 0.0):
      unsure = np.flatnonzero(path_std > MAX_PATH_STD)
      end = unsure[0] if len(unsure) else len(distance)
      self.path_distance = distance[:end]
      self.path_curvature = yaw_rate[:end] / np.maximum(speed[:end], 1.0)

  def _learn_offset(self, measured_curvature: float, v_ego: float) -> None:
    if len(self.path_distance):
      offset = (measured_curvature - self._path_curvature_at(self.travelled)) * v_ego ** 2
      self.measured_offset += self.dt / OFFSET_FILTER_TIME * (offset - self.measured_offset)
      self.measured_offset = float(np.clip(self.measured_offset, -MAX_OFFSET_LAT_ACCEL, MAX_OFFSET_LAT_ACCEL))

  def _advance(self, measured_curvature: float, v_ego: float) -> None:
    if not len(self.path_distance):
      return
    step = v_ego * self.dt
    curvature = measured_curvature - self.measured_offset / max(v_ego, MIN_HOLD_SPEED) ** 2
    self.heading_error += (curvature - self._path_curvature_at(self.travelled)) * step
    self.lateral_error += self.heading_error * step
    self.travelled += step

  def _path_curvature_at(self, distance: float) -> float:
    return float(np.interp(distance, self.path_distance, self.path_curvature))
