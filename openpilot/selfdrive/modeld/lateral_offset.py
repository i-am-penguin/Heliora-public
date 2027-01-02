"""
Camera lateral offset and adjacent-vehicle lateral buffer helpers for modeld.

CameraOffsetHelper is ported from sunnypilot (PR #1614, MIT License):
  Copyright (c) 2021-, Haibin Wen, sunnypilot, and contributors.
  Licensed under the MIT License (https://github.com/sunnypilot/sunnypilot).

LateralBufferController biases the lateral target away from an adjacent vehicle
detected by Tesla's blind-spot sensors (CarState.leftBlindspot / rightBlindspot)
while staying strictly inside lane boundaries and easing in and out of every shift.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
import numpy as np

from openpilot.common.transformations.model import medmodel_intrinsics, sbigmodel_intrinsics
from openpilot.selfdrive.heliora.laneless import fuse_corridor, opposite_clearance_m

# Camera lateral offset (mount off-center compensation)
CAMERA_OFFSET_MIN = -0.5  # meters
CAMERA_OFFSET_MAX = 0.5   # meters
DEFAULT_CAMERA_HEIGHT = 1.22  # meters
MIN_CAMERA_HEIGHT = 0.5   # meters (guard against corrupt calibration height)
CAMERA_OFFSET_SMOOTH_ALPHA = 0.1  # matches sunnypilot's 0.9/0.1 filter

# Adjacent-vehicle lateral buffer limits
MAX_BUFFER_OFFSET = 0.50  # meters max shift away from adjacent vehicle
MAX_TOTAL_OFFSET = 0.75   # meters, CameraOffset plus buffer. mount_envelope checks mounts up to this shift
MAX_OFFSET_RATE = 0.20    # meters/second max ramp-in and ramp-out rate
MAX_OFFSET_ACCEL = 0.20   # meters/second^2, so shifts start and end gently
CLEAR_HOLD_S = 1.5        # keep the shift this long after a side clears. Tesla sends blind-spot flags at 2 Hz
BLINDSPOT_SCALE = 0.6     # share of MAX_BUFFER_OFFSET for a vehicle that is only alongside (0.30 m)
PASS_OFFSET_RATE = 0.40   # meters/second, for a requested offset. It has to be ready before the obstacle
PASS_OFFSET_ACCEL = 0.40  # meters/second^2
MIN_SPEED_MS = 15.0 / 3.6  # urban / roundabout buffer; was 40 km/h and stayed off in slow traffic
MIN_LANE_PROB = 0.5        # minimum opposite lane-line confidence
MAX_ROAD_EDGE_STD = 1.0    # road-edge std threshold to treat as confident
MIN_OPPOSITE_LANE_CLEARANCE = 1.35       # m from car center to opposite lane line
MIN_OPPOSITE_ROAD_EDGE_CLEARANCE = 1.45  # m from car center to opposite road edge
LANE_CHANGE_PROB_THRESHOLD = 0.1         # disable when model predicts lane change


def clamp_camera_offset(offset: float | None) -> float:
  """Clamp CameraOffset param to [CAMERA_OFFSET_MIN, CAMERA_OFFSET_MAX] (-0.5..+0.5 m), treating invalid values as 0.0."""
  if offset is None:
    return 0.0
  try:
    val = float(offset)
  except (TypeError, ValueError):
    return 0.0
  if not math.isfinite(val):
    return 0.0
  return float(np.clip(val, CAMERA_OFFSET_MIN, CAMERA_OFFSET_MAX))


def apply_camera_offset(model_transform: np.ndarray, model_intrinsics: np.ndarray,
                        height: float, offset_m: float) -> np.ndarray:
  """
  Render the model input from a camera offset_m to the right, so the model steers offset_m to the left.

  The shear is applied in the model frame, where the horizon is always on row cy. In the camera frame the
  horizon moves with the mount pitch, and a shear around the wrong row also looks like a yaw error.
  """
  if not math.isfinite(offset_m) or offset_m == 0.0:
    return model_transform.astype(np.float32, copy=False)

  h = float(height) if (height is not None and math.isfinite(height)) else DEFAULT_CAMERA_HEIGHT
  h = max(h, MIN_CAMERA_HEIGHT)
  cy = float(model_intrinsics[1, 2])

  shear = np.eye(3, dtype=np.float32)
  shear[0, 1] = np.float32(offset_m / h)
  shear[0, 2] = np.float32(-(offset_m / h) * cy)
  return (model_transform @ shear).astype(np.float32)


def apply_camera_yaw(model_transform: np.ndarray, model_intrinsics: np.ndarray, yaw: float) -> np.ndarray:
  """Render the model input from a camera turned yaw (rad, small) to the right, so the model steers to the left."""
  turn = np.eye(3, dtype=np.float32)
  turn[0, 2] = np.float32(yaw * float(model_intrinsics[0, 0]))
  return (model_transform @ turn).astype(np.float32)


class CameraOffsetHelper:
  """
  Smoothly applies the CameraOffset parameter (and optional dynamic lateral offset)
  to modeld's main and extra camera warp matrices.

  Ported from sunnypilot's CameraOffsetHelper (MIT License).
  """

  def __init__(self) -> None:
    self.target_offset: float = 0.0
    self.actual_offset: float = 0.0

  def set_offset(self, offset: float | None) -> None:
    self.target_offset = clamp_camera_offset(offset)

  def step(self) -> float:
    self.actual_offset = (1.0 - CAMERA_OFFSET_SMOOTH_ALPHA) * self.actual_offset + CAMERA_OFFSET_SMOOTH_ALPHA * self.target_offset
    if abs(self.actual_offset - self.target_offset) < 1e-5:
      self.actual_offset = self.target_offset
    return self.actual_offset

  def apply(self, base_transform_main: np.ndarray, base_transform_extra: np.ndarray,
            height: float, extra_offset: float = 0.0, extra_yaw: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    total_offset = self.actual_offset + (extra_offset if math.isfinite(extra_offset) else 0.0)
    total_offset = float(np.clip(total_offset, -MAX_TOTAL_OFFSET, MAX_TOTAL_OFFSET))
    extra_yaw = extra_yaw if math.isfinite(extra_yaw) else 0.0
    if total_offset == 0.0 and extra_yaw == 0.0:
      return base_transform_main, base_transform_extra
    tfm_main = apply_camera_offset(base_transform_main, medmodel_intrinsics, height, total_offset)
    tfm_extra = apply_camera_offset(base_transform_extra, sbigmodel_intrinsics, height, total_offset)
    return apply_camera_yaw(tfm_main, medmodel_intrinsics, extra_yaw), apply_camera_yaw(tfm_extra, sbigmodel_intrinsics, extra_yaw)


@dataclass(frozen=True)
class LaneGeometry:
  """
  Near-field (x=0) lane-line and road-edge measurements from modelV2.
  Openpilot coordinate convention: y < 0 is LEFT, y > 0 is RIGHT.
  """
  left_lane_y: float | None = None
  left_lane_prob: float = 0.0
  right_lane_y: float | None = None
  right_lane_prob: float = 0.0
  left_road_edge_y: float | None = None
  left_road_edge_std: float = 1e6
  right_road_edge_y: float | None = None
  right_road_edge_std: float = 1e6
  adjacent_left: object | None = None
  adjacent_right: object | None = None
  can_cues: object | None = None


class LateralBufferController:
  """
  Computes a smooth, rate-limited lateral offset (in meters, same sign convention as
  CameraOffset) to gently shift away from an adjacent vehicle in the blind spot.

  Sign convention:
    - Left blindspot occupied  -> negative offset (shifts car RIGHT, away from left vehicle)
    - Right blindspot occupied -> positive offset (shifts car LEFT, away from right vehicle)
  """

  def __init__(self,
               max_offset: float = MAX_BUFFER_OFFSET,
               max_rate: float = MAX_OFFSET_RATE,
               min_speed_ms: float = MIN_SPEED_MS,
               min_lane_clearance: float = MIN_OPPOSITE_LANE_CLEARANCE,
               min_road_edge_clearance: float = MIN_OPPOSITE_ROAD_EDGE_CLEARANCE,
               min_lane_prob: float = MIN_LANE_PROB,
               max_road_edge_std: float = MAX_ROAD_EDGE_STD) -> None:
    self.max_offset = float(max_offset)
    self.max_rate = float(max_rate)
    self.min_speed_ms = float(min_speed_ms)
    self.min_lane_clearance = float(min_lane_clearance)
    self.min_road_edge_clearance = float(min_road_edge_clearance)
    self.min_lane_prob = float(min_lane_prob)
    self.max_road_edge_std = float(max_road_edge_std)
    self.reset()

  def reset(self) -> None:
    self.current_offset: float = 0.0
    self.target_offset: float = 0.0
    self.offset_rate: float = 0.0
    self.passing = False  # moving for a requested offset, or back from one
    self._held_scale = [0.0, 0.0]  # left, right
    self._hold_s = [0.0, 0.0]

  def _hold(self, l_scale: float, r_scale: float, dt: float) -> tuple[float, float]:
    """
    Keep a side's highest threat until CLEAR_HOLD_S after it clears, unless the other side is now occupied.
    Moving away can end Tesla's side warning. Moving back while the vehicle is still there would start it again.
    """
    scales = [l_scale, r_scale]
    for i, scale in enumerate(scales):
      if scale > 0.0:
        self._held_scale[i], self._hold_s[i] = max(scale, self._held_scale[i]), CLEAR_HOLD_S
      else:
        self._hold_s[i] -= dt
        if self._hold_s[i] <= 0.0 or scales[1 - i] > 0.0:
          self._held_scale[i], self._hold_s[i] = 0.0, 0.0
    return self._held_scale[0], self._held_scale[1]

  def _ramp(self, dt: float) -> None:
    """Move towards the target with limited speed and acceleration, slowing down in time to stop on it."""
    max_rate, max_accel = (PASS_OFFSET_RATE, PASS_OFFSET_ACCEL) if self.passing else (self.max_rate, MAX_OFFSET_ACCEL)
    error = self.target_offset - self.current_offset
    speed = min(max_rate, math.sqrt(max_accel * abs(error)))  # brakes at half the limit, which leaves room to follow it
    max_change = max_accel * dt
    self.offset_rate += float(np.clip(math.copysign(speed, error) - self.offset_rate, -max_change, max_change))
    step = self.offset_rate * dt
    if step * error >= 0.0 and abs(step) >= abs(error):
      self.current_offset, self.offset_rate = self.target_offset, 0.0
    else:
      self.current_offset = float(np.clip(self.current_offset + step, -self.max_offset, self.max_offset))

  def image_yaw(self, v_ego: float) -> float:
    """
    Angle (rad, + = left) between the lane and the path that follows the moving offset.

    A car that moves over is turned slightly in its lane. If the shifted image doesn't show that, the model sees
    the turn as an error and steers back, and it needs about 5 s to follow a shift instead of about 1 s.
    """
    return self.offset_rate / max(v_ego, self.min_speed_ms)

  def _compute_target(self,
                      enabled: bool,
                      v_ego: float,
                      left_blindspot: bool,
                      right_blindspot: bool,
                      lane_change_active: bool,
                      lanes: LaneGeometry,
                      dt: float,
                      left_threat_scale: float | None = None,
                      right_threat_scale: float | None = None,
                      keep_away_during_lane_change: bool = False,
                      left_side_collision: bool = False,
                      right_side_collision: bool = False,
                      requested_offset: float | None = None) -> float:
    if not enabled:
      return 0.0
    if not math.isfinite(v_ego) or v_ego < self.min_speed_ms:
      return 0.0
    if lane_change_active and not keep_away_during_lane_change:
      return 0.0

    if requested_offset is not None and math.isfinite(requested_offset):
      # The request wins over the buffer. If its side is taken, stay centered instead of moving toward the obstacle.
      side_taken = (left_blindspot or left_side_collision) if requested_offset > 0.0 else (right_blindspot or right_side_collision)
      if side_taken or lane_change_active:
        return 0.0
      sign = math.copysign(1.0, requested_offset)
      return sign * min(abs(requested_offset), self._lane_room(lanes), self._max_shift(sign, lanes))

    # On a road without a left lane line, the left side is the oncoming side of a two-way road.
    # Tesla's left blind-spot flag then often comes from a car passing the other way, which is not
    # a reason to move sideways, and never a reason to move toward the middle.
    left_edge = -lanes.left_road_edge_y if lanes.left_road_edge_y is not None else None
    right_edge = lanes.right_road_edge_y if lanes.right_road_edge_y is not None else None
    on_right_of_two_way = (
      left_edge is not None and right_edge is not None
      and lanes.left_road_edge_std <= self.max_road_edge_std
      and lanes.right_road_edge_std <= self.max_road_edge_std
      and left_edge > right_edge + 1.0
    )
    if lanes.left_lane_prob < self.min_lane_prob and on_right_of_two_way:
      left_blindspot = False
      left_threat_scale = 0.0

    # Resolve continuous threat scales (multi-cam) or binary BSM fallback
    l_scale = (
      float(np.clip(left_threat_scale, 0.0, 1.0))
      if (left_threat_scale is not None and math.isfinite(left_threat_scale))
      else (BLINDSPOT_SCALE if left_blindspot else 0.0)
    )
    r_scale = (
      float(np.clip(right_threat_scale, 0.0, 1.0))
      if (right_threat_scale is not None and math.isfinite(right_threat_scale))
      else (BLINDSPOT_SCALE if right_blindspot else 0.0)
    )

    l_scale, r_scale = self._hold(l_scale, r_scale, dt)

    # Disabled when neither side has threat or BOTH sides are boxed in
    if l_scale <= 0.0 and r_scale <= 0.0:
      return 0.0
    if l_scale > 0.0 and r_scale > 0.0:
      return 0.0

    # Shift away from the threat: RIGHT is a negative offset, LEFT a positive one
    desired_sign, threat_scale = (-1.0, l_scale) if l_scale > 0.0 else (1.0, r_scale)
    mag = min(self.max_offset * threat_scale, self._max_shift(desired_sign, lanes))
    offset = desired_sign * mag
    # Side-collision safety: never steer toward the warned side
    if left_side_collision and offset > 0.0:
      return 0.0
    if right_side_collision and offset < 0.0:
      return 0.0
    if left_side_collision and right_side_collision:
      return 0.0
    return offset

  def _lane_room(self, lanes: LaneGeometry) -> float:
    """
    How far the car can move from the middle of a lane with two clear lines.

    The lines are measured in the shifted image, so until the car has moved, the lane looks wider on the side it
    moves to. The lane width does not depend on the shift.
    """
    if lanes.left_lane_y is None or lanes.right_lane_y is None or min(lanes.left_lane_prob, lanes.right_lane_prob) < self.min_lane_prob:
      return 0.0
    return max(0.0, (lanes.right_lane_y - lanes.left_lane_y) / 2.0 - self.min_lane_clearance)

  def _max_shift(self, desired_sign: float, lanes: LaneGeometry) -> float:
    """How far the car can move toward desired_sign (+1 left, -1 right) and stay inside the lane."""
    if desired_sign < 0.0:
      # check RIGHT (opposite) lane line & road edge (y > 0)
      opp_lane_y = lanes.right_lane_y
      opp_lane_prob = lanes.right_lane_prob
      opp_edge_y = lanes.right_road_edge_y
      opp_edge_std = lanes.right_road_edge_std
      opp_lane_dist = opp_lane_y if opp_lane_y is not None else -1.0
      opp_edge_dist = opp_edge_y if opp_edge_y is not None else -1.0
    else:
      # check LEFT (opposite) lane line & road edge (y < 0)
      opp_lane_y = lanes.left_lane_y
      opp_lane_prob = lanes.left_lane_prob
      opp_edge_y = lanes.left_road_edge_y
      opp_edge_std = lanes.left_road_edge_std
      opp_lane_dist = -opp_lane_y if opp_lane_y is not None else -1.0
      opp_edge_dist = -opp_edge_y if opp_edge_y is not None else -1.0

    # lanes come from the shifted image. Until the car has moved over, they look further away on the opposite
    # side than they are. Distances from the lane center don't change with the shift. Without both lines,
    # assume the car has not moved yet.
    if (lanes.left_lane_y is not None and lanes.right_lane_y is not None and
        min(lanes.left_lane_prob, lanes.right_lane_prob) >= self.min_lane_prob):
      unmoved = max(0.0, -desired_sign * 0.5 * (lanes.left_lane_y + lanes.right_lane_y))
    else:
      unmoved = max(0.0, desired_sign * self.current_offset)
    opp_lane_dist -= unmoved
    opp_edge_dist -= unmoved

    # Painted opposite line still preferred when confident. When it is missing or
    # faded, fuse road edges and the model path so the buffer keeps working.
    painted_ok = (
      opp_lane_y is not None and math.isfinite(opp_lane_dist) and opp_lane_prob >= self.min_lane_prob
    )
    if painted_ok:
      max_mag = max(0.0, opp_lane_dist - self.min_lane_clearance)
    else:
      corridor = fuse_corridor(
        left_lane_y=lanes.left_lane_y,
        left_lane_prob=lanes.left_lane_prob,
        right_lane_y=lanes.right_lane_y,
        right_lane_prob=lanes.right_lane_prob,
        left_road_edge_y=lanes.left_road_edge_y,
        left_road_edge_std=lanes.left_road_edge_std,
        right_road_edge_y=lanes.right_road_edge_y,
        right_road_edge_std=lanes.right_road_edge_std,
        path_y=0.0,
        adjacent_left=getattr(lanes, "adjacent_left", None),
        adjacent_right=getattr(lanes, "adjacent_right", None),
        can=getattr(lanes, "can_cues", None),
      )
      fused_dist, fused_conf = opposite_clearance_m(corridor, shift_right=(desired_sign < 0.0))
      if not math.isfinite(fused_dist) or fused_conf < 0.25:
        fused_dist = 1.825
      max_mag = max(0.0, fused_dist - unmoved - self.min_lane_clearance)

    # Also guard against a confident opposite road edge / barrier
    if opp_edge_y is not None and math.isfinite(opp_edge_dist) and opp_edge_std < self.max_road_edge_std:
      edge_mag = max(0.0, opp_edge_dist - self.min_road_edge_clearance)
      max_mag = min(max_mag, edge_mag)
    return max_mag

  def _escape_offset(self, v_ego: float, left_blindspot: bool, right_blindspot: bool,
                     dt: float) -> float | None:
    """Full-lane escape when the longitudinal planner cannot stop at 3.48 m/s^2."""
    try:
      from openpilot.selfdrive.controls.lib import heliora_longitudinal_safety as safety_mod
      req = float(getattr(safety_mod, "ESCAPE_REQUEST_D", 0.0) or 0.0)
    except Exception:
      return None
    try:
      from openpilot.selfdrive.controls.lib import heliora_longitudinal_safety as safety_mod
      safety_mod.ESCAPE_LEFT_BLOCKED = bool(left_blindspot)
      safety_mod.ESCAPE_RIGHT_BLOCKED = bool(right_blindspot)
    except Exception:
      pass
    if abs(req) < 0.2 or v_ego < 16.7:
      return None
    # Hold the lane unless the requested adjacent lane is verified clear.
    if abs(req) > 1.0:
      side_clear = (not left_blindspot) if req > 0.0 else (not right_blindspot)
      if not side_clear:
        req = 0.0
    else:
      req = float(max(-0.70, min(0.70, req)))
    self.current_offset = float(req)
    self.target_offset = float(req)
    return self.current_offset

  def update(self,
             *,
             enabled: bool,
             lat_active: bool,
             v_ego: float,
             left_blindspot: bool,
             right_blindspot: bool,
             lane_change_active: bool,
             lanes: LaneGeometry,
             dt: float,
             left_threat_scale: float | None = None,
             right_threat_scale: float | None = None,
             keep_away_during_lane_change: bool = False,
             left_side_collision: bool = False,
             right_side_collision: bool = False,
             requested_offset: float | None = None) -> float:
    if not lat_active:
      self.reset()
      return 0.0

    escape = self._escape_offset(v_ego, left_blindspot, right_blindspot, dt)
    if escape is not None:
      return escape

    dt_safe = max(0.0, float(dt)) if math.isfinite(dt) else 0.0
    self.target_offset = self._compute_target(
      enabled=enabled,
      v_ego=v_ego,
      left_blindspot=left_blindspot,
      right_blindspot=right_blindspot,
      lane_change_active=lane_change_active,
      lanes=lanes,
      dt=dt_safe,
      left_threat_scale=left_threat_scale,
      right_threat_scale=right_threat_scale,
      keep_away_during_lane_change=keep_away_during_lane_change,
      left_side_collision=left_side_collision,
      right_side_collision=right_side_collision,
      requested_offset=requested_offset,
    )

    self.passing = requested_offset is not None or (self.passing and self.current_offset != 0.0)
    self._ramp(dt_safe)
    return self.current_offset
