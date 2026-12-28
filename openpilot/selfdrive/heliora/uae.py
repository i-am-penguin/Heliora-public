"""
Heliora UAE localization: pure logic (no cereal / params dependencies so it is unit-testable).

Features (all gated by params, see README):
  * Decode Tesla's speed-limit signals from DAS_status (0x39B) on the party CAN bus.
  * Optional speed-limit control: cap the cruise target at posted limit + user offset (default offset 0).
  * Advisory-only keep-right / slow-in-left-lane hints (never commands a lane change).
  * Conservative curve / roundabout slow-down tuning for openpilot's CurveSpeed.

Speed-limit enforcement context (researched Dec 2026):
  * Abu Dhabi removed its 20 km/h radar buffer on 12 Aug 2018: posted limit == enforcement threshold.
  * Dubai keeps a 20 km/h buffer until 28 Feb 2027 and removes it on 1 Mar 2027.
  The default offset is therefore 0 km/h (never above the posted limit).
"""
from __future__ import annotations

import math

KPH_TO_MS = 1.0 / 3.6
MPH_TO_KPH = 1.609344

# DAS_status.DAS_fusedSpeedLimit / DAS_visionOnlySpeedLimit (tesla_model3_party.dbc):
#   5 bit, factor 5 -> physical value in the car's display units (kph or mph)
#   VAL: 0 "UNKNOWN_SNA", 31 "NONE"  (physical 155)
TESLA_SL_UNKNOWN = 0.0
TESLA_SL_NONE = 155.0
TESLA_SL_MIN = 5.0
TESLA_SL_MAX = 150.0

# Hold the last valid limit this long when the signal briefly drops to UNKNOWN/NONE
SPEED_LIMIT_HOLD_S = 3.0

# Speed-limit control
OFFSET_MIN_KPH = -20
OFFSET_MAX_KPH = 20
MIN_CAP_KPH = 20.0  # never cap the cruise target below this, even with a negative offset

# Advisory thresholds
KEEP_RIGHT_MIN_LIMIT_KPH = 100.0   # only on highways / major roads
KEEP_RIGHT_SLOW_MARGIN_KPH = 20.0  # "slow" = more than this below the posted limit
KEEP_RIGHT_MIN_SPEED_KPH = 40.0
LANE_PROB_THRESHOLD = 0.5
ADJACENT_LANE_MIN_WIDTH_M = 2.4    # outer line / road edge must be at least this far beyond the lane line
ADVISORY_HOLD_S = 4.0             # condition must persist this long before the hint is shown

# Conservative curve tuning (stock openpilot: MAX_LAT_ACCEL 2.8, LOOKAHEAD_TIME 6.0)
CURVE_MAX_LAT_ACCEL_STOCK = 2.8
CURVE_MAX_LAT_ACCEL_UAE = 2.3
CURVE_LOOKAHEAD_STOCK = 6.0
CURVE_LOOKAHEAD_UAE = 7.0


def _finite(x) -> bool:
  try:
    return math.isfinite(float(x))
  except (TypeError, ValueError):
    return False


def snap_to_posted_kph(kph: float) -> float:
  """UAE limits are multiples of 10 km/h. Undo mph rounding (75 mph = 120.7), but leave other values alone."""
  posted = round(kph / 10.0) * 10.0
  return posted if abs(kph - posted) <= 1.0 else kph


def decode_tesla_speed_limit(value, units_kph: bool | None) -> float:
  """
  Convert one Tesla DAS speed-limit signal (already scaled by the DBC factor of 5) to km/h.
  Returns 0.0 when unknown / none / implausible.
  units_kph: True if the car displays km/h (DI_state.DI_speedUnits == KPH), False for mph,
  None if unknown (assume km/h, the UAE setting).
  """
  if not _finite(value):
    return 0.0
  v = float(value)
  if v <= TESLA_SL_UNKNOWN or v >= TESLA_SL_NONE:
    return 0.0
  if v < TESLA_SL_MIN or v > TESLA_SL_MAX:
    return 0.0
  if units_kph is False:
    v = snap_to_posted_kph(v * MPH_TO_KPH)
  return v


def select_tesla_speed_limit(fused, vision, units_kph: bool | None) -> float:
  """Prefer the fused (map + vision) limit, fall back to the vision-only limit. km/h, 0 if none."""
  lim = decode_tesla_speed_limit(fused, units_kph)
  if lim <= 0.0:
    lim = decode_tesla_speed_limit(vision, units_kph)
  return lim


class SpeedLimitTracker:
  """Debounces the decoded limit: holds the last valid value for SPEED_LIMIT_HOLD_S after dropouts."""

  def __init__(self, hold_s: float = SPEED_LIMIT_HOLD_S):
    self.hold_s = hold_s
    self.limit_kph = 0.0
    self._last_valid_t: float | None = None

  def update(self, limit_kph: float, t: float) -> float:
    if limit_kph > 0.0:
      self.limit_kph = float(limit_kph)
      self._last_valid_t = t
    elif self._last_valid_t is None or (t - self._last_valid_t) > self.hold_s:
      self.limit_kph = 0.0
    return self.limit_kph


def clamp_offset_kph(offset) -> float:
  if not _finite(offset):
    return 0.0
  return float(min(max(float(offset), OFFSET_MIN_KPH), OFFSET_MAX_KPH))


def speed_limit_cap_kph(limit_kph: float, offset_kph=0) -> float:
  """Cruise-target ceiling for a posted limit. 0 means 'no cap' (limit unknown)."""
  if not _finite(limit_kph) or limit_kph <= 0.0:
    return 0.0
  return max(float(limit_kph) + clamp_offset_kph(offset_kph), MIN_CAP_KPH)


def apply_speed_limit_cap(v_cruise_kph: float, limit_kph: float, offset_kph=0, enabled: bool = False) -> float:
  """Return the cruise target limited to posted limit + offset when enabled and the limit is known."""
  if not enabled:
    return v_cruise_kph
  cap = speed_limit_cap_kph(limit_kph, offset_kph)
  if cap <= 0.0:
    return v_cruise_kph
  return min(v_cruise_kph, cap)


def over_speed_limit(v_ego_ms: float, limit_kph: float, margin_kph: float = 3.0) -> bool:
  """Display helper: True when the car is clearly above the posted limit."""
  if limit_kph <= 0.0:
    return False
  return v_ego_ms / KPH_TO_MS > limit_kph + margin_kph


def lane_exists_to_right(lane_line_probs, lane_line_y0, road_edge_y0=None,
                         road_edge_std=None, path_y0=0.0, adjacent_right_y=None) -> bool:
  """
  Heuristic: is there a lane to the right of the ego lane?
  lane_line_probs: modelV2.laneLineProbs (index 2 = right lane line, 3 = outer right line)
  lane_line_y0: lateral offset y[0] of each lane line.

  Note: modelV2 uses openpilot's y-right convention in some call sites and y-left in
  others; this helper historically treated +y as left so a right-side y is negative.
  When painted lines are weak, fall back to the fused corridor (road edge, outer
  line, adjacent vehicle, model path) so keep-right still works on unmarked roads.
  """
  try:
    probs = list(lane_line_probs) if lane_line_probs is not None else []
    ys = list(lane_line_y0) if lane_line_y0 is not None else []
  except TypeError:
    return False

  right_prob = float(probs[2]) if len(probs) >= 3 else 0.0
  outer_prob = float(probs[3]) if len(probs) >= 4 else 0.0
  right_y = float(ys[2]) if len(ys) >= 3 else None
  outer_y = float(ys[3]) if len(ys) >= 4 else None
  left_prob = float(probs[1]) if len(probs) >= 2 else 0.0
  left_y = float(ys[1]) if len(ys) >= 2 else None

  # Preserve the original painted-line test when the right line is confident.
  if right_prob >= LANE_PROB_THRESHOLD and right_y is not None and _finite(right_y):
    if outer_prob >= LANE_PROB_THRESHOLD and outer_y is not None and _finite(outer_y):
      if right_y - outer_y >= ADJACENT_LANE_MIN_WIDTH_M:
        return True
    if road_edge_y0 is not None and _finite(road_edge_y0):
      if right_y - float(road_edge_y0) >= ADJACENT_LANE_MIN_WIDTH_M + 0.6:
        return outer_prob >= 0.3
    return False

  from openpilot.selfdrive.heliora.laneless import AdjacentVehicle, fuse_corridor
  adj = None
  if adjacent_right_y is not None and _finite(adjacent_right_y):
    adj = AdjacentVehicle(y_m=float(adjacent_right_y), confidence=0.8)
  edge_std = 0.3 if (road_edge_y0 is not None and _finite(road_edge_y0) and road_edge_std is None) else (
    float(road_edge_std) if road_edge_std is not None and _finite(road_edge_std) else 1e6
  )
  # Convert historical +y-left inputs into openpilot +y-right for the fuser when
  # the right line y is negative (the convention used by the overlay / unit tests).
  flip = right_y is not None and right_y < 0.0
  def _yr(v):
    if v is None or not _finite(v):
      return None
    return -float(v) if flip else float(v)

  corridor = fuse_corridor(
    left_lane_y=_yr(left_y),
    left_lane_prob=left_prob,
    right_lane_y=_yr(right_y),
    right_lane_prob=right_prob,
    right_road_edge_y=_yr(road_edge_y0) if road_edge_y0 is not None else None,
    right_road_edge_std=edge_std,
    path_y=float(path_y0) if _finite(path_y0) else 0.0,
    outer_right_y=_yr(outer_y),
    outer_right_prob=outer_prob,
    adjacent_right=adj,
  )
  return bool(corridor.lane_to_right)


def keep_right_advisory(limit_kph: float, v_ego_ms: float, lane_to_right: bool,
                        left_blinker: bool = False, right_blinker: bool = False) -> bool:
  """
  Advisory only. True when on a highway (posted limit >= 100 km/h), a lane exists to the right,
  the car is well below the posted limit, and no blinker is on (driver may be maneuvering).
  """
  if left_blinker or right_blinker or not lane_to_right:
    return False
  if limit_kph < KEEP_RIGHT_MIN_LIMIT_KPH:
    return False
  v_kph = v_ego_ms / KPH_TO_MS
  if v_kph < KEEP_RIGHT_MIN_SPEED_KPH:
    return False
  return v_kph < limit_kph - KEEP_RIGHT_SLOW_MARGIN_KPH


class AdvisoryDebounce:
  """Shows an advisory only after the raw condition has been true for hold_s."""

  def __init__(self, hold_s: float = ADVISORY_HOLD_S):
    self.hold_s = hold_s
    self._since: float | None = None

  def update(self, active: bool, t: float) -> bool:
    if not active:
      self._since = None
      return False
    if self._since is None:
      self._since = t
    return (t - self._since) >= self.hold_s



def curve_params(conservative: bool) -> tuple[float, float]:
  """(max lateral accel m/s^2, lookahead s) for CurveSpeed."""
  if conservative:
    return CURVE_MAX_LAT_ACCEL_UAE, CURVE_LOOKAHEAD_UAE
  return CURVE_MAX_LAT_ACCEL_STOCK, CURVE_LOOKAHEAD_STOCK

# --- Tesla CAN vision helpers (cloud/tesla-can-vision) ---
TESLA_SPEED_LIMIT_NONE = 155.0
TESLA_SPEED_LIMIT_MIN_KPH = 5.0
TESLA_SPEED_LIMIT_MAX_KPH = 150.0

# UAE posted-limit envelope used only to reject impossible decoded values.
UAE_SPEED_LIMIT_MIN_KPH = 20.0
UAE_SPEED_LIMIT_MAX_KPH = 160.0

# DAS_distanceUnits: 0 kilometers, 1 miles
DAS_UNITS_MILES = 1

# DAS_trafficLightColor
TFL_NONE = 0
TFL_RED = 1
TFL_GREEN = 2
TFL_YELLOW = 3

# DAS_longCollisionWarning values that indicate a stop-line / sign target
LCW_STOPSIGN_STOPLINE = 4
LCW_TFL_STOPLINE = 5

# DAS_ACC_report target types
ACC_REPORT_STOP_SIGN = 6
ACC_REPORT_TRAFFIC_LIGHT = 7


def tesla_limit_to_kph(raw_scaled: float, distance_units: int | None) -> float | None:
  """Convert a already-scaled Tesla speed-limit signal to km/h.

  Returns None when the signal is SNA, NONE, or outside the Tesla/UAE envelope.
  """
  if raw_scaled is None or not math.isfinite(raw_scaled):
    return None
  if raw_scaled <= 0.0 or raw_scaled >= TESLA_SPEED_LIMIT_NONE - 0.1:
    return None
  if raw_scaled < TESLA_SPEED_LIMIT_MIN_KPH or raw_scaled > TESLA_SPEED_LIMIT_MAX_KPH:
    return None
  kph = float(raw_scaled)
  if distance_units == DAS_UNITS_MILES:
    kph = snap_to_posted_kph(kph * MPH_TO_KPH)
  if kph < UAE_SPEED_LIMIT_MIN_KPH or kph > UAE_SPEED_LIMIT_MAX_KPH:
    return None
  return kph


def resolve_uae_speed_limit_kph(
  fused_raw: float,
  vision_raw: float,
  acc_raw: float,
  distance_units: int | None,
) -> float | None:
  """Pick a conservative UAE speed limit from Tesla CAN sources.

  Preference: lowest valid of fused, vision-only, and ACC speed limit.
  ACC limit on DAS_status2 is already in mph in the Model 3 DBC.
  """
  candidates: list[float] = []
  for raw in (fused_raw, vision_raw):
    kph = tesla_limit_to_kph(raw, distance_units)
    if kph is not None:
      candidates.append(kph)

  if acc_raw is not None and math.isfinite(acc_raw) and acc_raw > 0.0:
    # DAS_accSpeedLimit SNA is 1023 after scaling? DBC factor 0.4, SNA raw 1023.
    # Parser returns physical mph. Treat > 160 mph as SNA/NONE.
    if acc_raw < 200.0:
      acc_kph = snap_to_posted_kph(float(acc_raw) * MPH_TO_KPH)
      if UAE_SPEED_LIMIT_MIN_KPH <= acc_kph <= UAE_SPEED_LIMIT_MAX_KPH:
        candidates.append(acc_kph)

  if not candidates:
    return None
  return float(min(candidates))


def sign_caution_from_das(
  traffic_light_color: int,
  stop_line_dist_m: float,
  long_collision_warning: int,
  acc_report: int,
) -> tuple[bool, bool]:
  """Return (stop_sign_ahead, red_or_yellow_light_ahead) from Tesla CAN vision."""
  stop_sign = (
    long_collision_warning == LCW_STOPSIGN_STOPLINE
    or acc_report == ACC_REPORT_STOP_SIGN
  )
  light = (
    traffic_light_color in (TFL_RED, TFL_YELLOW)
    or long_collision_warning == LCW_TFL_STOPLINE
    or acc_report == ACC_REPORT_TRAFFIC_LIGHT
  )
  if math.isfinite(stop_line_dist_m) and stop_line_dist_m > 80.0:
    # Far stop-line reports are ignored for caution flags
    if traffic_light_color == TFL_NONE:
      light = long_collision_warning == LCW_TFL_STOPLINE or acc_report == ACC_REPORT_TRAFFIC_LIGHT
  return bool(stop_sign), bool(light)
