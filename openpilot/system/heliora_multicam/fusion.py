"""
Multi-Camera Perception Fusion for Heliora (comma four + Jetson Tap-Box).

Combines comma's front modelV2 lane/path estimates + Tesla CAN BSM with Jetson
side/rear camera observations:
  1. Lane-center & mount-tilt fusion: inverse-variance fusion of comma lane lines with
     repeater wheel-level lane markings, with strict consistency gating and mount-tilt
     rescue when both repeaters confirm a valid lane width.
  2. Distance-scaled adjacent-vehicle buffer: replaces binary CAN BSM with measured
     lateral gap (m) and lateral closing speed (m/s) so the buffer shift scales smoothly
     with actual threat distance instead of over-reacting to distant adjacent traffic.
  3. Lane-change clearance gating: blocks lane changes if a vehicle is alongside OR
     approaching rapidly from behind in the target lane (TTC < 3.5 s).
  4. Full graceful fallback: whenever multi-cam data is disabled, missing, stale
     (>150 ms), low-confidence, or physically inconsistent, falls back cleanly to
     stock comma + CAN BSM behavior with zero steering/panda limit changes.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import math
import numpy as np

from openpilot.selfdrive.modeld.lateral_offset import LaneGeometry
from openpilot.system.heliora_multicam.planning import (
  CutInLead,
  compute_planning_cues,
)
from tools.heliora_tapbox.protocol import (
  PerceptionPacket,
  SideLaneObservation,
  SideVehicleTrack,
)

# Freshness & gating constants
MAX_PERCEPTION_AGE_MS = 150.0
MIN_SIDE_LANE_CONF = 0.45
MIN_VEHICLE_CONF = 0.45
VALID_LANE_WIDTH_MIN_M = 2.6
VALID_LANE_WIDTH_MAX_M = 4.6
MAX_SINGLE_SIDE_DISAGREEMENT_M = 0.45

# Distance-scaled lateral buffer parameters
GAP_NO_SHIFT_M = 2.00     # >= 2.0 m lateral gap (and not closing) -> 0.0 m buffer shift
GAP_FULL_SHIFT_M = 1.00   # <= 1.0 m lateral gap -> full 1.0x buffer shift (up to 0.25 m)
LAT_CLOSING_BOOST_MPS = 0.35  # lateral encroachment speed that boosts threat scale

# Lane-change clearance gating
LC_SIDE_X_MIN_M = -12.0
LC_SIDE_X_MAX_M = 6.0
LC_ADJ_MAX_GAP_M = 2.5
LC_REAR_MIN_TTC_S = 3.5
LC_REAR_MAX_DIST_M = 45.0


@dataclass(frozen=True)
class FusedMultiCamOutput:
  """Outputs consumed by modeld, LateralBufferController, and DesireHelper."""
  lanes: LaneGeometry
  lane_center_correction_m: float  # openpilot camera-offset sign (+ shifts left, - shifts right)
  lane_confidence: float
  left_threat_scale: float         # [0, 1] continuous threat for LateralBufferController
  right_threat_scale: float        # [0, 1] continuous threat for LateralBufferController
  left_gap_m: float | None
  right_gap_m: float | None
  left_lane_change_blocked: bool
  right_lane_change_blocked: bool
  multicam_active: bool
  fallback_reason: str = ""
  left_occupied: bool = False
  right_occupied: bool = False
  cut_in: CutInLead = field(default_factory=CutInLead)
  rear_cross_active: bool = False
  rear_cross_closing_mps: float = 0.0
  rear_cross_side: str = ""
  can_vision_active: bool = False
  left_blindspot_level: int = 0
  right_blindspot_level: int = 0
  side_collision_warning: int = 0
  side_collision_avoid: int = 0
  lane_departure_warning: int = 0
  auto_lane_change_state: int = 0
  lss_state: int = 0
  resolved_speed_limit_kph: float | None = None
  fused_speed_limit: float = 0.0
  vision_speed_limit: float = 0.0
  acc_speed_limit_mph: float = 0.0
  stop_line_dist_m: float = 0.0
  traffic_light_color: int = 0
  long_collision_warning: int = 0
  acc_report: int = 0
  stop_sign_ahead: bool = False
  traffic_light_ahead: bool = False
  left_side_collision: bool = False
  right_side_collision: bool = False
  keep_away_during_lane_change: bool = False


def _compute_side_threat(tracks: tuple[SideVehicleTrack, ...], side: str) -> tuple[float, float | None]:
  """
  Compute continuous threat scale in [0, 1] and closest measured lateral gap (m)
  for adjacent vehicles on the specified side ("left" or "right").
  """
  best_threat = 0.0
  min_gap: float | None = None
  for tr in tracks:
    if tr.side != side or tr.confidence < MIN_VEHICLE_CONF:
      continue
    if not (math.isfinite(tr.lateral_gap_m) and math.isfinite(tr.longitudinal_m)):
      continue
    # Only consider vehicles alongside ego for lateral buffer
    if tr.longitudinal_m < -8.0 or tr.longitudinal_m > 5.0:
      continue
    gap = max(0.0, float(tr.lateral_gap_m))
    if min_gap is None or gap < min_gap:
      min_gap = gap

    # Continuous distance scale: 0 at >= GAP_NO_SHIFT_M, 1 at <= GAP_FULL_SHIFT_M
    if gap >= GAP_NO_SHIFT_M:
      dist_scale = 0.0
    elif gap <= GAP_FULL_SHIFT_M:
      dist_scale = 1.0
    else:
      dist_scale = (GAP_NO_SHIFT_M - gap) / (GAP_NO_SHIFT_M - GAP_FULL_SHIFT_M)

    # Boost if adjacent vehicle is actively encroaching laterally toward ego
    encroach_boost = 0.0
    if math.isfinite(tr.lateral_closing_mps) and tr.lateral_closing_mps > 0.10 and gap < 2.6:
      encroach_boost = min(0.5, tr.lateral_closing_mps / max(0.1, LAT_CLOSING_BOOST_MPS) * 0.5)

    threat = float(np.clip((dist_scale + encroach_boost) * min(1.0, tr.confidence / 0.7), 0.0, 1.0))
    if threat > best_threat:
      best_threat = threat

  return best_threat, min_gap


def _is_side_blocked_for_lane_change(tracks: tuple[SideVehicleTrack, ...], target_side: str) -> bool:
  """
  Returns True if side or rear cameras show an adjacent vehicle OR a fast-approaching
  rear vehicle in the target lane (TTC < LC_REAR_MIN_TTC_S).
  """
  rear_side = f"rear_{target_side}"
  for tr in tracks:
    if tr.confidence < MIN_VEHICLE_CONF:
      continue
    if tr.side not in (target_side, rear_side):
      continue
    if not (math.isfinite(tr.longitudinal_m) and math.isfinite(tr.lateral_gap_m)):
      continue
    if tr.lateral_gap_m > LC_ADJ_MAX_GAP_M:
      continue
    # Adjacent zone
    if LC_SIDE_X_MIN_M <= tr.longitudinal_m <= LC_SIDE_X_MAX_M:
      return True
    # Fast rear approach zone
    if -LC_REAR_MAX_DIST_M <= tr.longitudinal_m < LC_SIDE_X_MIN_M:
      if math.isfinite(tr.closing_speed_mps) and tr.closing_speed_mps > 1.0:
        ttc = abs(tr.longitudinal_m) / tr.closing_speed_mps
        if ttc < LC_REAR_MIN_TTC_S:
          return True
  return False


class MultiCamFusionEngine:
  """
  Stateless-plus-smoothed fusion of comma modelV2 + CAN BSM + Jetson multi-camera perception.
  """

  def __init__(
    self,
    max_age_ms: float = MAX_PERCEPTION_AGE_MS,
    max_center_correction_m: float = 0.60,
    correction_smooth_alpha: float = 0.25,
  ) -> None:
    self.max_age_ms = float(max_age_ms)
    self.max_center_correction_m = float(max_center_correction_m)
    self.correction_smooth_alpha = float(correction_smooth_alpha)
    self._smoothed_correction_m: float = 0.0

  def reset(self) -> None:
    self._smoothed_correction_m = 0.0

  def _fallback(
    self,
    comma_lanes: LaneGeometry,
    can_left_bsm: bool,
    can_right_bsm: bool,
    reason: str,
  ) -> FusedMultiCamOutput:
    # Smoothly decay any prior lane-center correction back to 0.0
    self._smoothed_correction_m *= (1.0 - self.correction_smooth_alpha)
    if abs(self._smoothed_correction_m) < 1e-4:
      self._smoothed_correction_m = 0.0
    return FusedMultiCamOutput(
      lanes=comma_lanes,
      lane_center_correction_m=self._smoothed_correction_m,
      lane_confidence=max(0.40, 0.5 * (comma_lanes.left_lane_prob + comma_lanes.right_lane_prob)),
      left_threat_scale=1.0 if can_left_bsm else 0.0,
      right_threat_scale=1.0 if can_right_bsm else 0.0,
      left_gap_m=None,
      right_gap_m=None,
      left_lane_change_blocked=bool(can_left_bsm),
      right_lane_change_blocked=bool(can_right_bsm),
      multicam_active=False,
      fallback_reason=reason,
      left_occupied=bool(can_left_bsm),
      right_occupied=bool(can_right_bsm),
    )

  def _fuse_lanes(
    self,
    comma_lanes: LaneGeometry,
    side_lanes: SideLaneObservation,
  ) -> tuple[LaneGeometry, float]:
    """
    Fuse comma near-field lane lines with repeater wheel-level lane markings.
    Returns (fused_lanes, raw_lane_center_correction_m).

    Openpilot sign convention:
      left_lane_y < 0, right_lane_y > 0.
      lane_center_y = 0.5 * (left_lane_y + right_lane_y).
      If lane_center_y < 0, the true lane center is to the LEFT of ego ->
      positive CameraOffset shifts ego LEFT toward the lane center:
        correction_m = -lane_center_y_bias.
    """
    sl_ok = (
      side_lanes.left_lane_y_m is not None
      and math.isfinite(side_lanes.left_lane_y_m)
      and side_lanes.left_lane_conf >= MIN_SIDE_LANE_CONF
    )
    sr_ok = (
      side_lanes.right_lane_y_m is not None
      and math.isfinite(side_lanes.right_lane_y_m)
      and side_lanes.right_lane_conf >= MIN_SIDE_LANE_CONF
    )

    if not sl_ok and not sr_ok:
      return comma_lanes, 0.0

    # Check if both repeaters see a physically valid lane width (mount-tilt invariant!)
    both_repeaters_valid = False
    if sl_ok and sr_ok:
      assert side_lanes.left_lane_y_m is not None and side_lanes.right_lane_y_m is not None
      w_side = side_lanes.right_lane_y_m - side_lanes.left_lane_y_m
      if VALID_LANE_WIDTH_MIN_M <= w_side <= VALID_LANE_WIDTH_MAX_M:
        both_repeaters_valid = True

    # Fuse left lane line
    fused_ly = comma_lanes.left_lane_y
    fused_lp = comma_lanes.left_lane_prob
    if sl_ok:
      assert side_lanes.left_lane_y_m is not None
      if comma_lanes.left_lane_y is None or not math.isfinite(comma_lanes.left_lane_y):
        fused_ly = side_lanes.left_lane_y_m
        fused_lp = side_lanes.left_lane_conf
      else:
        disagree = abs(side_lanes.left_lane_y_m - comma_lanes.left_lane_y)
        if both_repeaters_valid or disagree <= MAX_SINGLE_SIDE_DISAGREEMENT_M:
          w_c = max(0.05, comma_lanes.left_lane_prob)
          # Repeaters look straight down at wheel-level markings -> higher weight when both agree
          w_s = side_lanes.left_lane_conf * (1.8 if both_repeaters_valid else 1.0)
          fused_ly = (w_c * comma_lanes.left_lane_y + w_s * side_lanes.left_lane_y_m) / (w_c + w_s)
          fused_lp = min(1.0, max(comma_lanes.left_lane_prob, side_lanes.left_lane_conf))

    # Fuse right lane line
    fused_ry = comma_lanes.right_lane_y
    fused_rp = comma_lanes.right_lane_prob
    if sr_ok:
      assert side_lanes.right_lane_y_m is not None
      if comma_lanes.right_lane_y is None or not math.isfinite(comma_lanes.right_lane_y):
        fused_ry = side_lanes.right_lane_y_m
        fused_rp = side_lanes.right_lane_conf
      else:
        disagree = abs(side_lanes.right_lane_y_m - comma_lanes.right_lane_y)
        if both_repeaters_valid or disagree <= MAX_SINGLE_SIDE_DISAGREEMENT_M:
          w_c = max(0.05, comma_lanes.right_lane_prob)
          w_s = side_lanes.right_lane_conf * (1.8 if both_repeaters_valid else 1.0)
          fused_ry = (w_c * comma_lanes.right_lane_y + w_s * side_lanes.right_lane_y_m) / (w_c + w_s)
          fused_rp = min(1.0, max(comma_lanes.right_lane_prob, side_lanes.right_lane_conf))

    fused = LaneGeometry(
      left_lane_y=fused_ly,
      left_lane_prob=float(fused_lp),
      right_lane_y=fused_ry,
      right_lane_prob=float(fused_rp),
      left_road_edge_y=comma_lanes.left_road_edge_y,
      left_road_edge_std=comma_lanes.left_road_edge_std,
      right_road_edge_y=comma_lanes.right_road_edge_y,
      right_road_edge_std=comma_lanes.right_road_edge_std,
    )

    # Compute lane-center correction when both repeaters confirm true lane center
    # relative to comma's perceived lane center (rescues severe comma mount tilt/yaw!)
    correction_m = 0.0
    if both_repeaters_valid and comma_lanes.left_lane_y is not None and comma_lanes.right_lane_y is not None:
      assert side_lanes.left_lane_y_m is not None and side_lanes.right_lane_y_m is not None
      comma_center_y = 0.5 * (comma_lanes.left_lane_y + comma_lanes.right_lane_y)
      side_center_y = 0.5 * (side_lanes.left_lane_y_m + side_lanes.right_lane_y_m)
      # If side_center_y < comma_center_y, true lane center is further LEFT than comma thinks
      # -> positive offset shifts ego LEFT
      raw_bias = comma_center_y - side_center_y
      correction_m = float(np.clip(raw_bias, -self.max_center_correction_m, self.max_center_correction_m))

    return fused, correction_m

  def fuse(
    self,
    *,
    enabled: bool,
    comma_lanes: LaneGeometry,
    can_left_bsm: bool,
    can_right_bsm: bool,
    perception: PerceptionPacket | None,
    perception_age_ms: float,
    v_ego_mps: float = 0.0,
  ) -> FusedMultiCamOutput:
    if not enabled:
      return self._fallback(comma_lanes, can_left_bsm, can_right_bsm, reason="disabled")
    if perception is None:
      return self._fallback(comma_lanes, can_left_bsm, can_right_bsm, reason="no_feed")
    if not math.isfinite(perception_age_ms) or perception_age_ms > self.max_age_ms:
      return self._fallback(comma_lanes, can_left_bsm, can_right_bsm, reason="stale_feed")

    fused_lanes, raw_corr = self._fuse_lanes(comma_lanes, perception.lanes)
    self._smoothed_correction_m = (
      (1.0 - self.correction_smooth_alpha) * self._smoothed_correction_m
      + self.correction_smooth_alpha * raw_corr
    )

    left_threat, left_gap = _compute_side_threat(perception.vehicles, "left")
    right_threat, right_gap = _compute_side_threat(perception.vehicles, "right")

    # Safety-conservative fusion with CAN BSM:
    # - If side cameras detect a vehicle on that side, use the continuous distance-scaled threat.
    # - If CAN BSM is active AND side cameras see no vehicle at all (e.g. occlusion/dropout),
    #   keep a conservative fallback threat of 0.6 so we never degrade below stock BSM safety.
    if can_left_bsm and left_gap is None:
      left_threat = max(left_threat, 0.6)
    if can_right_bsm and right_gap is None:
      right_threat = max(right_threat, 0.6)

    lc_left_blocked = bool(can_left_bsm) or _is_side_blocked_for_lane_change(perception.vehicles, "left")
    lc_right_blocked = bool(can_right_bsm) or _is_side_blocked_for_lane_change(perception.vehicles, "right")

    cues = compute_planning_cues(perception.vehicles, v_ego_mps=v_ego_mps)
    # Occupancy is reported for planning; lateral threat stays distance-scaled
    # so a far adjacent car (gap >= 2.0 m) still produces 0.0 buffer shift.
    if cues.left_occupied and left_gap is None:
      left_gap = cues.left_gap_m
    if cues.right_occupied and right_gap is None:
      right_gap = cues.right_gap_m

    return FusedMultiCamOutput(
      lanes=fused_lanes,
      lane_center_correction_m=float(self._smoothed_correction_m),
      lane_confidence=max(0.40, 0.5 * (fused_lanes.left_lane_prob + fused_lanes.right_lane_prob)),
      left_threat_scale=float(left_threat),
      right_threat_scale=float(right_threat),
      left_gap_m=left_gap,
      right_gap_m=right_gap,
      left_lane_change_blocked=lc_left_blocked,
      right_lane_change_blocked=lc_right_blocked,
      multicam_active=True,
      fallback_reason="",
      left_occupied=bool(cues.left_occupied or can_left_bsm),
      right_occupied=bool(cues.right_occupied or can_right_bsm),
      cut_in=cues.cut_in,
      rear_cross_active=bool(cues.rear_cross_active),
      rear_cross_closing_mps=float(cues.rear_cross_closing_mps),
      rear_cross_side=cues.rear_cross_side,
    )
