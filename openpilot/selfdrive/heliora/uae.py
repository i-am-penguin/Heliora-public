"""UAE road-rule helpers for Tesla speed-limit and sign CAN outputs.

Tesla reports fused / vision speed limits on DAS_status. UAE roads are metric,
with common posted limits of 40 km/h in school and urban zones, 60-80 km/h on
arterials, and 100-140 km/h on highways. This module never invents a limit when
Tesla reports SNA or NONE, and it never raises a driver-set cruise speed.
"""
from __future__ import annotations

import math

# Tesla DAS_fusedSpeedLimit / DAS_visionOnlySpeedLimit VAL_ table uses raw 31 = NONE.
# After DBC scaling (factor 5) that is 155. Raw 0 = UNKNOWN_SNA.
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
    kph *= 1.609344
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
      acc_kph = float(acc_raw) * 1.609344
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
