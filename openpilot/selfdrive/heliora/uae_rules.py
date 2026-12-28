"""
Heliora UAE Traffic Rule Engine (Emirate-aware, date-aware, safety-first).

Verified UAE legal & regulatory sources (researched Dec 2026):
  1. Abu Dhabi speed buffer removal (12 Aug 2018): 20 km/h radar grace buffer abolished;
     posted speed limit == enforcement threshold.
     - Arabian Business / Gulf News / The National (Aug 2018)
  2. Abu Dhabi smart fog speed reduction: mandatory 80 km/h cap on major highways during fog
     alerts displayed on smart LED gantries.
     - Gulf News / The National (Oct 2026)
  3. Abu Dhabi E311 (Sheikh Mohammed bin Rashid Al Maktoum Rd) speed cut (14 Sep 2026):
     reduced from 120 km/h to 100 km/h between Sheikh Zayed bin Sultan St and Al Khaleej Al Arabi St.
     - Abu Dhabi Mobility / Gulf News / Khaleej Times (Sep 2026)
  4. UAE Federal Overtaking & Keep-Right Rules (effective 1 Jan 2027, Cabinet Decision No. 174 of 2026):
     strict keep-right / lane discipline, six prohibited overtaking locations, right-side overtaking
     prohibited except in slow queue traffic or when the lead vehicle is turning left.
     - UAE Ministry of Interior (moi.gov.ae/en/media-center/news/110926n01), Gulf News (Nov 2026)
  5. Dubai speed buffer removal & 30 km/h school zones (effective 1 Mar 2027):
     20 km/h speed buffer abolished across Dubai (with revised limits on 20 roads) and 30 km/h
     enforced in school zones.
     - RTA Dubai / Arabian Business / Khaleej Times / Al Kabban (Dec 2026)
  6. UAE Roundabout Right-of-Way (Federal Decree-Law No. 14 of 2024 on Traffic Regulation, Art. 6):
     at roundabouts without signals or police direction, traffic already circulating / approaching
     from the LEFT has priority.
     - Federal Decree-Law No. 14 of 2024 Art. 6; RTA Driver Handbook; Gulf News / LEXAI (Nov 2026)
"""
from __future__ import annotations

import datetime as dt
import math
from dataclasses import dataclass
from enum import StrEnum
from collections.abc import Iterable

from openpilot.selfdrive.heliora.uae import KPH_TO_MS, keep_right_advisory
from openpilot.selfdrive.heliora.uae_osm import MapContext, UAEMapIndex
from openpilot.selfdrive.heliora.uae_signs import FusedSpeedLimit


class Emirate(StrEnum):
  ABU_DHABI = "ABU_DHABI"
  DUBAI = "DUBAI"
  SHARJAH = "SHARJAH"
  AJMAN = "AJMAN"
  UMM_AL_QUWAIN = "UMM_AL_QUWAIN"
  RAS_AL_KHAIMAH = "RAS_AL_KHAIMAH"
  FUJAIRAH = "FUJAIRAH"
  OUTSIDE_UAE = "OUTSIDE_UAE"


# Statutory effective dates
ABU_DHABI_NO_BUFFER_DATE = dt.date(2018, 8, 12)
E311_100KPH_DATE = dt.date(2026, 9, 14)
UAE_OVERTAKING_RULES_2027_DATE = dt.date(2027, 1, 1)
DUBAI_NO_BUFFER_AND_SCHOOL_30_DATE = dt.date(2027, 3, 1)

# UAE timezone (Asia/Dubai, UTC+4, no DST)
UAE_TZ = dt.timezone(dt.timedelta(hours=4))

# Coarse bounding polygons (lat, lon) for UAE emirates (ordered from smallest/most specific to Abu Dhabi)
_EMIRATE_POLYGONS: tuple[tuple[Emirate, tuple[tuple[float, float], ...]], ...] = (
  (Emirate.AJMAN, (
    (25.37, 55.41), (25.46, 55.41), (25.46, 55.56), (25.37, 55.56),
  )),
  (Emirate.UMM_AL_QUWAIN, (
    (25.46, 55.50), (25.63, 55.50), (25.63, 55.82), (25.46, 55.82),
  )),
  (Emirate.RAS_AL_KHAIMAH, (
    (25.55, 55.75), (26.08, 55.75), (26.08, 56.25), (25.55, 56.25),
  )),
  (Emirate.FUJAIRAH, (
    (24.92, 56.05), (25.62, 56.05), (25.62, 56.42), (24.92, 56.42),
  )),
  (Emirate.SHARJAH, (
    (25.27, 55.35), (25.40, 55.35), (25.40, 56.05), (25.15, 56.05), (25.15, 55.58), (25.27, 55.45),
  )),
  (Emirate.DUBAI, (
    (24.79, 54.90), (25.34, 54.90), (25.34, 55.58), (24.79, 55.58),
  )),
  (Emirate.ABU_DHABI, (
    (22.60, 51.50), (24.95, 51.50), (24.95, 56.05), (22.60, 56.05),
  )),
)


def _point_in_polygon(lat: float, lon: float, poly: tuple[tuple[float, float], ...]) -> bool:
  inside = False
  n = len(poly)
  j = n - 1
  for i in range(n):
    yi, xi = poly[i]
    yj, xj = poly[j]
    if ((yi > lat) != (yj > lat)) and (lon < (xj - xi) * (lat - yi) / ((yj - yi) + 1e-12) + xi):
      inside = not inside
    j = i
  return inside


def resolve_emirate(lat: float, lon: float) -> Emirate:
  """Resolve WGS-84 (lat, lon) to a UAE Emirate (or OUTSIDE_UAE)."""
  if not (math.isfinite(lat) and math.isfinite(lon)):
    return Emirate.OUTSIDE_UAE
  if not (22.5 <= lat <= 26.2 and 51.4 <= lon <= 56.5):
    return Emirate.OUTSIDE_UAE
  for emirate, poly in _EMIRATE_POLYGONS:
    if _point_in_polygon(lat, lon, poly):
      return emirate
  return Emirate.ABU_DHABI


def get_radar_buffer_kph(emirate: Emirate, on_date: dt.date | None = None) -> int:
  """
  Informational statutory radar buffer for the emirate on on_date.
  NOTE: Heliora's default speed-limit control offset is ALWAYS 0 km/h (never intentionally exceeds
  posted limit). This helper is used for strictness warnings and HUD enforcement-threshold display.
  """
  d = on_date or dt.date.today()
  if emirate == Emirate.ABU_DHABI:
    return 0 if d >= ABU_DHABI_NO_BUFFER_DATE else 20
  if emirate == Emirate.DUBAI:
    return 0 if d >= DUBAI_NO_BUFFER_AND_SCHOOL_30_DATE else 20
  if emirate == Emirate.OUTSIDE_UAE:
    return 0
  return 20


def is_school_zone_active(now_local: dt.datetime) -> bool:
  """
  UAE school-zone active hours (Mon-Fri; UAE weekend is Sat-Sun):
    * Mon-Thu: 06:45-09:00 and 13:30-16:00 (Asia/Dubai UTC+4)
    * Fri:     06:45-09:00 and 11:00-13:30 (half-day)
  """
  wd = now_local.weekday()  # 0=Mon .. 6=Sun
  if wd >= 5:
    return False
  mins = now_local.hour * 60 + now_local.minute
  morning = (6 * 60 + 45) <= mins <= (9 * 60)
  if wd == 4:  # Friday
    afternoon = (11 * 60) <= mins <= (13 * 60 + 30)
  else:
    afternoon = (13 * 60 + 30) <= mins <= (16 * 60)
  return morning or afternoon


def effective_school_zone_limit_kph(emirate: Emirate, on_date: dt.date, map_limit_kph: float = 0.0) -> float:
  """Dubai enforces 30 km/h school zones from 1 Mar 2027; 40 km/h default otherwise unless signed lower."""
  if emirate == Emirate.DUBAI and on_date >= DUBAI_NO_BUFFER_AND_SCHOOL_30_DATE:
    return 30.0
  if map_limit_kph > 0.0:
    return min(map_limit_kph, 40.0)
  return 40.0


def active_school_limit_kph(
  emirate: Emirate, now_local: dt.datetime, map_limit_kph: float, posted_kph: float, v_ego_ms: float,
) -> float:
  """
  Limit for a mapped school zone the car is in, 0 when none applies.

  Map zones are circles that also cover highways next to the school. Those are recognizable by a
  posted limit above 60 km/h, or without one, by a speed nobody drives on a school street.
  """
  if posted_kph > 60.0 or (posted_kph <= 0.0 and v_ego_ms * 3.6 > 75.0):
    return 0.0
  clock_set = now_local.date() >= dt.date(2026, 1, 1)  # until the clock is set, assume the zone is active
  if clock_set and not is_school_zone_active(now_local):
    return 0.0
  return effective_school_zone_limit_kph(emirate, now_local.date(), map_limit_kph)


@dataclass(frozen=True)
class RoundaboutActor:
  """Tracked vehicle near/inside a roundabout (ego-centric frame: +x ahead, +y left)."""
  x_m: float
  y_m: float
  vx_ms: float
  vy_ms: float


@dataclass(frozen=True)
class RoundaboutDecision:
  active: bool = False
  should_yield: bool = False
  target_speed_kph: float = 0.0  # 0 means no roundabout speed cap
  min_ttc_s: float = float("inf")
  reason: str = ""


def evaluate_roundabout_yield(
  distance_to_entry_m: float,
  v_ego_ms: float,
  actors: Iterable[RoundaboutActor] = (),
  sign_ahead: bool = False,
  inside: bool = False,
) -> RoundaboutDecision:
  """
  UAE Roundabout Yielding Logic (Federal Decree-Law No. 14 of 2024, Art. 6):
  Traffic already circulating / approaching from the LEFT has priority.

  Approach speed profile:
    * 120 m -> 35 m: smooth deceleration ramp from 55 km/h down to 30 km/h
    * <= 35 m: entry speed 25 km/h; if any circulating vehicle is approaching from the left
      sector (y > 0.5 m, -5 m <= x <= 40 m) with TTC <= 4.5 s or distance <= 30 m, command YIELD (0 km/h).
    * inside: the ego is the circulating traffic and has priority, so it never yields to entries.
  """
  if inside:
    return RoundaboutDecision(active=True, should_yield=False, target_speed_kph=25.0, reason="roundabout_inside_priority")
  active = (math.isfinite(distance_to_entry_m) and distance_to_entry_m <= 120.0) or sign_ahead
  if not active:
    return RoundaboutDecision(active=False)

  dist = distance_to_entry_m if math.isfinite(distance_to_entry_m) else 60.0
  if dist > 35.0:
    frac = min(1.0, max(0.0, (dist - 35.0) / 85.0))
    approach_kph = 30.0 + 25.0 * frac
    return RoundaboutDecision(
      active=True,
      should_yield=False,
      target_speed_kph=round(approach_kph, 1),
      reason="roundabout_approach",
    )

  # Within yield evaluation zone (<= 35 m to entry line)
  min_ttc = float("inf")
  must_yield = False
  for a in actors:
    # Left-priority sector: circulating traffic on ego's left (+y) heading toward entry conflict zone (vy < 0 or near entry)
    if a.y_m > 0.5 and -5.0 <= a.x_m <= 40.0:
      lateral_dist = a.y_m
      closing_speed = -a.vy_ms  # approaching ego's entry path from the left
      dist_2d = math.hypot(max(0.0, a.x_m - dist), a.y_m)
      ttc = (lateral_dist / closing_speed) if closing_speed > 0.5 else float("inf")
      if ttc < min_ttc:
        min_ttc = ttc
      if ttc <= 4.5 or (dist_2d <= 28.0 and (closing_speed > 0.2 or math.hypot(a.vx_ms, a.vy_ms) > 2.0)):
        must_yield = True

  if must_yield:
    return RoundaboutDecision(
      active=True,
      should_yield=True,
      target_speed_kph=0.0,
      min_ttc_s=round(min_ttc, 2) if math.isfinite(min_ttc) else float("inf"),
      reason="yield_left_priority_art6",
    )

  return RoundaboutDecision(
    active=True,
    should_yield=False,
    target_speed_kph=25.0,
    min_ttc_s=round(min_ttc, 2) if math.isfinite(min_ttc) else float("inf"),
    reason="roundabout_clear_proceed",
  )


@dataclass(frozen=True)
class LaneDisciplineDecision:
  keep_right_hint: bool = False
  allow_left_lane_change: bool = True
  allow_right_lane_change: bool = True
  right_overtake_prohibited: bool = False
  no_lane_change_reason: str = ""


def evaluate_lane_discipline(
  limit_kph: float,
  v_ego_ms: float,
  lane_to_right: bool,
  map_ctx: MapContext,
  no_overtaking_sign: bool = False,
  left_blinker: bool = False,
  right_blinker: bool = False,
  lead_turning_left: bool = False,
  on_date: dt.date | None = None,
) -> LaneDisciplineDecision:
  """
  UAE Lane Discipline & 1 Jan 2027 Overtaking Rules (Cabinet Decision No. 174 of 2026):
    * Keep-right advisory when travelling slow on a highway with an open lane to the right.
    * Prohibit lane changes inside tunnels, explicit solid-line zones, or within immediate toll gantries.
    * Prohibit right-side overtaking in free-flowing traffic (>= 40 km/h) unless lead is turning left.
    * Prohibit left overtaking when a NO_OVERTAKING sign is active.
  """
  d = on_date or dt.date.today()
  v_kph = v_ego_ms / KPH_TO_MS
  keep_right = keep_right_advisory(limit_kph, v_ego_ms, lane_to_right, left_blinker, right_blinker)

  if map_ctx.in_tunnel:
    return LaneDisciplineDecision(
      keep_right_hint=False,
      allow_left_lane_change=False,
      allow_right_lane_change=False,
      right_overtake_prohibited=True,
      no_lane_change_reason="tunnel_no_lane_change",
    )

  if map_ctx.in_no_lane_change_zone:
    reason = "toll_gantry_no_lane_change" if map_ctx.near_toll_gate else "solid_line_no_lane_change"
    return LaneDisciplineDecision(
      keep_right_hint=keep_right,
      allow_left_lane_change=False,
      allow_right_lane_change=False,
      right_overtake_prohibited=True,
      no_lane_change_reason=reason,
    )

  allow_left = not no_overtaking_sign
  # Right-side overtaking rule (strictly enforced from 1 Jan 2027; always good practice in UAE):
  # Allowed only in slow queue traffic (< 40 km/h) or when lead vehicle is signaling a left turn.
  strict_2027 = d >= UAE_OVERTAKING_RULES_2027_DATE
  right_overtake_blocked = (v_kph >= 40.0) and (not lead_turning_left) and (strict_2027 or limit_kph >= 80.0)
  # Note: moving back to a slower right lane (keep-right) is allowed; right-overtake flag warns/blocks passing on right.
  return LaneDisciplineDecision(
    keep_right_hint=keep_right,
    allow_left_lane_change=allow_left,
    allow_right_lane_change=True,
    right_overtake_prohibited=right_overtake_blocked,
    no_lane_change_reason="no_overtaking_sign" if no_overtaking_sign else "",
  )


@dataclass(frozen=True)
class UAERuleOutput:
  emirate: Emirate
  radar_buffer_kph: int
  effective_speed_limit_kph: float
  recommended_cruise_cap_kph: float  # target cap in km/h when speed_cap_active is True
  speed_cap_active: bool
  speed_limit_source: str
  fog_cap_active: bool
  school_zone_active: bool
  roundabout: RoundaboutDecision
  lane_discipline: LaneDisciplineDecision
  advisory_text: str


class UAERuleEngine:
  """
  Stateful UAE driving rule engine combining GPS emirate resolution, OSM UAE map context,
  fused CAN+camera speed limits, school zone schedules, fog limits, 2027 overtaking rules,
  and Federal Decree-Law No. 14 of 2024 Art. 6 roundabout yielding.

  All speed-affecting outputs are strictly gated by opt-in flags (default OFF).
  """

  def __init__(self, map_index: UAEMapIndex | None = None):
    self.map_index = map_index if map_index is not None else UAEMapIndex.load()

  def evaluate(
    self,
    *,
    lat: float,
    lon: float,
    v_ego_ms: float,
    fused_speed: FusedSpeedLimit,
    now_local: dt.datetime | None = None,
    lane_to_right: bool = False,
    left_blinker: bool = False,
    right_blinker: bool = False,
    roundabout_actors: Iterable[RoundaboutActor] = (),
    # Opt-in behavior flags (default OFF where they affect speed)
    speed_limit_control_enabled: bool = False,
    speed_limit_offset_kph: float = 0.0,
    fog_control_enabled: bool = False,
    school_zone_control_enabled: bool = False,
    roundabout_yield_enabled: bool = False,
  ) -> UAERuleOutput:
    now = now_local or dt.datetime.now(UAE_TZ)
    today = now.date()
    emirate = resolve_emirate(lat, lon)
    buffer_kph = get_radar_buffer_kph(emirate, today)
    map_ctx = self.map_index.query(lat, lon, on_date=today)

    # 1. Start with fused CAN + camera + corridor/tunnel speed limit (pick lowest valid)
    base_limit = fused_speed.limit_kph
    limit_src = fused_speed.source
    for map_lim, tag in (
      (map_ctx.corridor_speed_limit_kph, "osm_corridor"),
      (map_ctx.tunnel_speed_limit_kph, "osm_tunnel"),
    ):
      if map_lim > 0.0 and (base_limit <= 0.0 or map_lim < base_limit):
        base_limit = map_lim
        limit_src = tag

    # 2. School zone check (camera sign OR OSM zone during active Mon-Fri hours)
    in_sz = map_ctx.in_school_zone or fused_speed.school_zone_detected
    sz_active = in_sz and is_school_zone_active(now)
    sz_limit = effective_school_zone_limit_kph(emirate, today, map_ctx.school_zone_limit_kph) if sz_active else 0.0
    if sz_active and (base_limit <= 0.0 or sz_limit < base_limit):
      base_limit = sz_limit
      limit_src = "school_zone"

    # 3. Fog VMS check (Abu Dhabi / Dubai 80 km/h fog limit)
    fog_active = fused_speed.fog_active
    if fog_active and (base_limit <= 0.0 or 80.0 < base_limit):
      base_limit = 80.0
      limit_src = "camera_vms_fog"

    # 4. Roundabout yielding (Art. 6 left-priority)
    rb = evaluate_roundabout_yield(
      distance_to_entry_m=map_ctx.roundabout_distance_m,
      v_ego_ms=v_ego_ms,
      actors=roundabout_actors,
      sign_ahead=fused_speed.roundabout_ahead_detected,
      inside=map_ctx.near_roundabout and map_ctx.roundabout_distance_m <= 0.0,
    )

    # 5. Lane discipline & 1 Jan 2027 overtaking rules
    lane_disc = evaluate_lane_discipline(
      limit_kph=base_limit,
      v_ego_ms=v_ego_ms,
      lane_to_right=lane_to_right,
      map_ctx=map_ctx,
      no_overtaking_sign=fused_speed.no_overtaking_detected,
      left_blinker=left_blinker,
      right_blinker=right_blinker,
      on_date=today,
    )

    # 6. Compute opt-in cruise cap (0.0 means do not alter cruise speed)
    caps: list[float] = []
    if speed_limit_control_enabled and base_limit > 0.0:
      clamped_off = min(max(float(speed_limit_offset_kph), -20.0), 20.0)
      caps.append(max(20.0, base_limit + clamped_off))
    if fog_control_enabled and fog_active:
      caps.append(80.0)
    if school_zone_control_enabled and sz_active:
      caps.append(sz_limit)
    if roundabout_yield_enabled and rb.active:
      caps.append(0.0 if rb.should_yield else rb.target_speed_kph)

    speed_cap_active = len(caps) > 0
    recommended_cap = min(caps) if speed_cap_active else 0.0
    # Special case: if roundabout yield demands 0.0 (stop), preserve 0.0 via rb.should_yield
    # Distinguish "no cap" (0.0 when caps is empty) vs "stop" (rb.should_yield and roundabout_yield_enabled).

    # 7. Concise HUD advisory string
    advisories: list[str] = []
    if rb.should_yield:
      advisories.append("YIELD LEFT (ROUNDABOUT)")
    elif fog_active:
      advisories.append("FOG 80 KM/H")
    elif sz_active:
      advisories.append(f"SCHOOL ZONE {int(sz_limit)} KM/H")
    elif map_ctx.in_tunnel:
      advisories.append("TUNNEL - NO LANE CHANGE")
    elif map_ctx.near_toll_gate:
      advisories.append(f"{map_ctx.toll_operator.upper()} TOLL GATE")
    elif lane_disc.keep_right_hint:
      advisories.append("KEEP RIGHT")

    return UAERuleOutput(
      emirate=emirate,
      radar_buffer_kph=buffer_kph,
      effective_speed_limit_kph=base_limit,
      recommended_cruise_cap_kph=recommended_cap,
      speed_cap_active=speed_cap_active,
      speed_limit_source=limit_src,
      fog_cap_active=fog_active,
      school_zone_active=sz_active,
      roundabout=rb,
      lane_discipline=lane_disc,
      advisory_text=" | ".join(advisories),
    )


def apply_uae_rule_speed_cap(v_cruise_kph: float, rule_out: UAERuleOutput) -> float:
  """Apply opt-in UAE rule-engine cruise cap (including 0 km/h yield) without altering speed when inactive."""
  if not rule_out.speed_cap_active:
    return v_cruise_kph
  return min(float(v_cruise_kph), float(rule_out.recommended_cruise_cap_kph))
