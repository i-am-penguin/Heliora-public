"""Parse Tesla DAS camera-vision CAN outputs and fuse them with optional side-camera tracks.

The comma harness already intercepts Autopilot party-bus frames. DAS_status (0x39B),
DAS_status2 (0x389), DAS_road (0x25D) and DAS_settings (0x293) carry blind-spot,
side-collision, lane-departure, auto-lane-change, speed-limit and stop-line vision
results from the car's own cameras. No extra cables are required.

DAS_lanes and UI_driverAssistRoadSign exist on the older Model S/X tesla_can.dbc
but are not present on the Model 3/Y party DBC used by the 2026 Model Y Juniper.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
import math
import time
from typing import Any

from openpilot.selfdrive.heliora.uae import resolve_uae_speed_limit_kph, sign_caution_from_das
from openpilot.selfdrive.modeld.lateral_offset import BLINDSPOT_SCALE, MAX_BUFFER_OFFSET

# DAS_status (923 / 0x39B)
DAS_STATUS_ADDR = 923
DAS_STATUS2_ADDR = 905
DAS_ROAD_ADDR = 605
DAS_SETTINGS_ADDR = 659

BSM_NONE = 0
BSM_LEVEL_1 = 1
BSM_LEVEL_2 = 2
BSM_SNA = 3

SCW_NONE = 0
SCW_LEFT = 1
SCW_RIGHT = 2
SCW_BOTH = 3

SCA_NONE = 0
SCA_AVOID_LEFT = 1   # obstacle on the left: steer right, away from it
# Model 3/Y DBC labels 2 as AVOID_RIGHT, but public HW3/HW4 logs rest at 2 with
# SCW=NONE for entire segments. Treat 2 as idle unless SCW also flags the right.
SCA_IDLE_OR_AVOID_RIGHT = 2
SCA_SNA = 3

LDW_NONE = 0
LDW_LEFT = 1
LDW_RIGHT = 2
LDW_LEFT_SEVERE = 3
LDW_RIGHT_SEVERE = 4
LDW_SNA = 5

# Auto lane change states that mean a side obstacle or closing rear vehicle
ALC_LEFT_BLOCK_STATES = frozenset({
  11,  # ALC_WAITING_FOR_SIDE_OBST_TO_PASS_L
  15,  # ALC_ABORT_SIDE_OBSTACLE_PRESENT_L
  22,  # ALC_BLOCKED_VEH_TTC_L
  23,  # ALC_BLOCKED_VEH_TTC_AND_USS_L
})
ALC_RIGHT_BLOCK_STATES = frozenset({
  12,  # ALC_WAITING_FOR_SIDE_OBST_TO_PASS_R
  16,  # ALC_ABORT_SIDE_OBSTACLE_PRESENT_R
  24,  # ALC_BLOCKED_VEH_TTC_R
  25,  # ALC_BLOCKED_VEH_TTC_AND_USS_R
})

LSS_BLINDSPOT = 5
LSS_ELK = 3
LSS_LKA = 2
LSS_LDW = 1

# Share of MAX_BUFFER_OFFSET to move away: alongside, alongside with Tesla's stronger warning, drifting into us.
THREAT_GENTLE = BLINDSPOT_SCALE
THREAT_STRONG = 0.80
THREAT_COLLISION = 1.00

CAN_VISION_MAX_AGE_S = 1.5  # DAS_status comes at 2 Hz


def _as_int(value: Any, default: int = 0) -> int:
  try:
    return int(value)
  except (TypeError, ValueError):
    return default


def _as_float(value: Any, default: float = 0.0) -> float:
  try:
    out = float(value)
  except (TypeError, ValueError):
    return default
  return out if math.isfinite(out) else default


def bsm_occupied(level: int) -> bool:
  """Match existing carstate: any non-zero BSM including SNA counts as occupied."""
  return int(level) != BSM_NONE


def bsm_threat_scale(level: int) -> float:
  level = int(level)
  if level == BSM_LEVEL_2:
    return THREAT_STRONG
  if level in (BSM_LEVEL_1, BSM_SNA):
    return THREAT_GENTLE if level == BSM_LEVEL_1 else THREAT_STRONG
  return 0.0


@dataclass(frozen=True)
class TeslaCanVision:
  valid: bool = False
  left_blindspot_level: int = 0
  right_blindspot_level: int = 0
  side_collision_warning: int = 0
  side_collision_avoid: int = 0
  side_collision_inhibit: bool = False
  lane_departure_warning: int = 0
  auto_lane_change_state: int = 0
  lss_state: int = 0
  fused_speed_limit: float = 0.0
  vision_speed_limit: float = 0.0
  acc_speed_limit_mph: float = 0.0
  distance_units: int = 0
  resolved_speed_limit_kph: float | None = None
  stop_line_dist_m: float = 0.0
  traffic_light_color: int = 0
  long_collision_warning: int = 0
  acc_report: int = 0
  stop_sign_ahead: bool = False
  traffic_light_ahead: bool = False
  left_threat_scale: float = 0.0
  right_threat_scale: float = 0.0
  left_lane_change_blocked: bool = False
  right_lane_change_blocked: bool = False
  left_side_collision: bool = False
  right_side_collision: bool = False
  keep_away_during_lane_change: bool = False

  @property
  def left_occupied(self) -> bool:
    return bsm_occupied(self.left_blindspot_level) or self.left_side_collision

  @property
  def right_occupied(self) -> bool:
    return bsm_occupied(self.right_blindspot_level) or self.right_side_collision


def vision_from_signals(
  das_status: dict[str, Any] | None,
  das_status2: dict[str, Any] | None = None,
  das_road: dict[str, Any] | None = None,
  das_settings: dict[str, Any] | None = None,
) -> TeslaCanVision:
  """Build TeslaCanVision from already-decoded CAN signal dictionaries."""
  if not das_status:
    return TeslaCanVision()

  left_bsm = _as_int(das_status.get("DAS_blindSpotRearLeft", 0))
  right_bsm = _as_int(das_status.get("DAS_blindSpotRearRight", 0))
  scw = _as_int(das_status.get("DAS_sideCollisionWarning", 0))
  sca = _as_int(das_status.get("DAS_sideCollisionAvoid", 0))
  inhibit = bool(_as_int(das_status.get("DAS_sideCollisionInhibit", 0)))
  ldw = _as_int(das_status.get("DAS_laneDepartureWarning", 0))
  alc = _as_int(das_status.get("DAS_autoLaneChangeState", 0))
  fused = _as_float(das_status.get("DAS_fusedSpeedLimit", 0.0))
  vision_lim = _as_float(das_status.get("DAS_visionOnlySpeedLimit", 0.0))

  status2 = das_status2 or {}
  lss = _as_int(status2.get("DAS_lssState", 0))
  acc_lim = _as_float(status2.get("DAS_accSpeedLimit", 0.0))
  lcw = _as_int(status2.get("DAS_longCollisionWarning", 0))
  acc_report = _as_int(status2.get("DAS_ACC_report", 0))

  road = das_road or {}
  stop_dist = _as_float(road.get("DAS_stopLineDist", 0.0))
  tfl = _as_int(road.get("DAS_trafficLightColor", 0))

  settings = das_settings or {}
  units = _as_int(settings.get("DAS_distanceUnits", 0))

  left_scw = scw in (SCW_LEFT, SCW_BOTH)
  right_scw = scw in (SCW_RIGHT, SCW_BOTH)
  # AVOID_LEFT means Tesla is avoiding a left-side obstacle (steer right).
  left_sca = sca == SCA_AVOID_LEFT
  # Do not treat the observed idle value 2 as a right-side avoid unless SCW agrees.
  right_sca = (sca == SCA_IDLE_OR_AVOID_RIGHT) and right_scw

  left_threat = bsm_threat_scale(left_bsm)
  right_threat = bsm_threat_scale(right_bsm)
  if left_scw or left_sca:
    left_threat = THREAT_COLLISION
  if right_scw or right_sca:
    right_threat = THREAT_COLLISION

  left_block = (
    bsm_occupied(left_bsm) or left_scw or left_sca or alc in ALC_LEFT_BLOCK_STATES or lss == LSS_BLINDSPOT
  )
  right_block = (
    bsm_occupied(right_bsm) or right_scw or right_sca or alc in ALC_RIGHT_BLOCK_STATES or lss == LSS_BLINDSPOT
  )

  resolved = resolve_uae_speed_limit_kph(fused, vision_lim, acc_lim, units)
  stop_sign, tfl_ahead = sign_caution_from_das(tfl, stop_dist, lcw, acc_report)

  return TeslaCanVision(
    valid=True,
    left_blindspot_level=left_bsm,
    right_blindspot_level=right_bsm,
    side_collision_warning=scw,
    side_collision_avoid=sca,
    side_collision_inhibit=inhibit,
    lane_departure_warning=ldw,
    auto_lane_change_state=alc,
    lss_state=lss,
    fused_speed_limit=fused,
    vision_speed_limit=vision_lim,
    acc_speed_limit_mph=acc_lim,
    distance_units=units,
    resolved_speed_limit_kph=resolved,
    stop_line_dist_m=stop_dist,
    traffic_light_color=tfl,
    long_collision_warning=lcw,
    acc_report=acc_report,
    stop_sign_ahead=stop_sign,
    traffic_light_ahead=tfl_ahead,
    left_threat_scale=float(left_threat),
    right_threat_scale=float(right_threat),
    left_lane_change_blocked=bool(left_block),
    right_lane_change_blocked=bool(right_block),
    left_side_collision=bool(left_scw or left_sca),
    right_side_collision=bool(right_scw or right_sca),
    keep_away_during_lane_change=bool(left_scw or right_scw or left_sca or right_sca),
  )


def fuse_can_vision(fused: Any, das: TeslaCanVision) -> Any:
  """OR Tesla CAN vision into a FusedMultiCamOutput. Camera tracks stay authoritative when present."""
  if das is None or not das.valid:
    return fused

  left_threat = max(float(fused.left_threat_scale), float(das.left_threat_scale))
  right_threat = max(float(fused.right_threat_scale), float(das.right_threat_scale))
  # Camera fusion already folds binary CAN BSM. Replacing a 1.0 binary fallback
  # with a gentle level-1 scale is allowed only when DAS reports level 1 and
  # neither camera nor SCW/SCA asked for a stronger threat.
  if fused.multicam_active:
    left_threat = max(float(fused.left_threat_scale), float(das.left_threat_scale))
    right_threat = max(float(fused.right_threat_scale), float(das.right_threat_scale))
  else:
    # CAN-only: use level-aware scales. If DAS is valid, prefer it over binary 1.0
    # so level 1 stays gentle and level 2 stays strong.
    left_threat = float(das.left_threat_scale)
    right_threat = float(das.right_threat_scale)
    if fused.left_occupied and left_threat <= 0.0:
      left_threat = THREAT_STRONG
    if fused.right_occupied and right_threat <= 0.0:
      right_threat = THREAT_STRONG

  reason = fused.fallback_reason
  if not fused.multicam_active:
    reason = "can_vision" if not reason or reason in ("disabled", "no_feed", "stale_feed") else reason

  return replace(
    fused,
    left_threat_scale=left_threat,
    right_threat_scale=right_threat,
    left_lane_change_blocked=bool(fused.left_lane_change_blocked or das.left_lane_change_blocked),
    right_lane_change_blocked=bool(fused.right_lane_change_blocked or das.right_lane_change_blocked),
    left_occupied=bool(fused.left_occupied or das.left_occupied),
    right_occupied=bool(fused.right_occupied or das.right_occupied),
    fallback_reason=reason,
    can_vision_active=True,
    left_blindspot_level=int(das.left_blindspot_level),
    right_blindspot_level=int(das.right_blindspot_level),
    side_collision_warning=int(das.side_collision_warning),
    side_collision_avoid=int(das.side_collision_avoid),
    lane_departure_warning=int(das.lane_departure_warning),
    auto_lane_change_state=int(das.auto_lane_change_state),
    lss_state=int(das.lss_state),
    resolved_speed_limit_kph=das.resolved_speed_limit_kph,
    fused_speed_limit=float(das.fused_speed_limit),
    vision_speed_limit=float(das.vision_speed_limit),
    acc_speed_limit_mph=float(das.acc_speed_limit_mph),
    stop_line_dist_m=float(das.stop_line_dist_m),
    traffic_light_color=int(das.traffic_light_color),
    long_collision_warning=int(das.long_collision_warning),
    acc_report=int(das.acc_report),
    stop_sign_ahead=bool(das.stop_sign_ahead),
    traffic_light_ahead=bool(das.traffic_light_ahead),
    left_side_collision=bool(das.left_side_collision),
    right_side_collision=bool(das.right_side_collision),
    keep_away_during_lane_change=bool(das.keep_away_during_lane_change),
  )


class TeslaCanVisionParser:
  """Live CANParser wrapper for Tesla Model 3/Y Autopilot party bus."""

  def __init__(self, dbc_name: str = "tesla_model3_party", bus: int = 2) -> None:
    from opendbc.can.parser import CANParser
    nan = float("nan")
    self.cp = CANParser(dbc_name, [
      ("DAS_status", nan),
      ("DAS_status2", nan),
      ("DAS_road", nan),
      ("DAS_settings", nan),
    ], bus)
    self.last_vision = TeslaCanVision()
    self.last_update_nanos = 0
    self.last_counter = -1.0
    self.last_heard = time.monotonic()

  def update(self, can_list) -> TeslaCanVision:
    updated = self.cp.update(can_list)
    now = int(can_list[-1][0]) if can_list else self.last_update_nanos
    counter = self.cp.vl["DAS_status"]["DAS_statusCounter"]
    # The same counter again is a frozen message. The parser lets the first few of those through.
    fresh = DAS_STATUS_ADDR in updated and counter != self.last_counter
    if fresh:
      self.last_counter, self.last_update_nanos = counter, now
    elif now - self.last_update_nanos > CAN_VISION_MAX_AGE_S * 1e9:
      self.last_vision = TeslaCanVision()
    if fresh or self.last_vision.valid:
      status2 = dict(self.cp.vl["DAS_status2"]) if "DAS_status2" in self.cp.vl else None
      road = dict(self.cp.vl["DAS_road"]) if "DAS_road" in self.cp.vl else None
      settings = dict(self.cp.vl["DAS_settings"]) if "DAS_settings" in self.cp.vl else None
      self.last_vision = vision_from_signals(dict(self.cp.vl["DAS_status"]), status2, road, settings)
    return self.last_vision

  def update_from_capnp_bytes(self, can_strs) -> TeslaCanVision:
    now = time.monotonic()
    if not can_strs:
      if now - self.last_heard > CAN_VISION_MAX_AGE_S:
        self.last_vision = TeslaCanVision()  # the whole bus is silent
      return self.last_vision
    self.last_heard = now
    from openpilot.selfdrive.pandad import can_capnp_to_list
    return self.update(can_capnp_to_list(can_strs))


def clamp_away_from_collision(offset: float, das: TeslaCanVision | None) -> float:
  """Never steer toward a Tesla side-collision warning or avoid request."""
  if das is None or not das.valid or not math.isfinite(offset):
    return 0.0 if not math.isfinite(offset) else offset
  # CameraOffset / buffer sign: + shifts LEFT, - shifts RIGHT
  if das.left_side_collision and offset > 0.0:
    offset = 0.0
  if das.right_side_collision and offset < 0.0:
    offset = 0.0
  if das.left_side_collision and das.right_side_collision:
    offset = 0.0
  # Lane departure: do not shift further toward the departing side
  ldw = das.lane_departure_warning
  if ldw in (LDW_LEFT, LDW_LEFT_SEVERE) and offset > 0.0:
    offset = 0.0
  if ldw in (LDW_RIGHT, LDW_RIGHT_SEVERE) and offset < 0.0:
    offset = 0.0
  return float(max(-MAX_BUFFER_OFFSET, min(MAX_BUFFER_OFFSET, offset)))
