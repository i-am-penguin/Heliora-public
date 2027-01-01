"""
Heliora FSD-parity planner overlays for 2026 Tesla Model Y HW4 + comma four.

Pure logic (no cereal / panda). All commanded accelerations stay inside the
Tesla opendbc / panda limits (-3.48 .. +2.0 m/s^2). Driver override is never
modified. Features that need gear, park, summon, hazard, or blinker TX are
rejected here: panda Tesla TX is limited to DAS_steeringControl, DAS_control,
and APS_eacMonitor.

Inputs already on the car:
  * DAS_road (0x25D): DAS_trafficLightColor, DAS_stopLineDist
  * DAS_status (0x39B): blind spots, speed limit, side collision, ALC state
  * DAS_status2 / DAS_settings, turn stalk / UI_warning blinkers, DAS_bodyControls wipers
  * modelV2 leads, shouldStop, lane lines, road edges
  * openpilot driverMonitoringState.noResponseForceDecel (already slows to stop)
  * UAE rule engine / OSM index (school, roundabout, toll, tunnel)
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import IntEnum
from typing import Any

from openpilot.selfdrive.heliora.gap_choice import FrontCar, GapChooser, GapInputs
from openpilot.selfdrive.heliora.nav_lane_change import SETTLE_S, Lane, NavLaneChangePlanner, NavLaneInputs, Steady
from openpilot.selfdrive.heliora.siren import SirenSlowdown
from openpilot.selfdrive.heliora.visibility import CAP_KPH, View

OVERTAKE_LANE_CONFIRM_S = 1.0  # the lane to the left must be seen this long without a break
TESLA_ACCEL_MIN = -3.48
TESLA_ACCEL_MAX = 2.0
KPH_TO_MS = 1.0 / 3.6
MERGE_BELOW_LIMIT_KPH = 10.0
CAP_FADE_JERK = 1.0
ROUNDABOUT_APPROACH_CAP_KPH = 25.0  # v5 approach cap for mapped roundabouts
ROUNDABOUT_DECEL_FLOOR = -1.5      # gentle: map-based roundabout braking never goes harder than this

# DAS_road.DAS_trafficLightColor
TL_NONE = 0
TL_RED = 1
TL_GREEN = 2
TL_YELLOW = 3

# DAS_status.DAS_sideCollisionWarning / Avoid
SCW_NONE = 0
SCA_NONE = 0

STOP_LINE_INVALID_M = 254.0
STOP_LINE_HOLD_M = 3.5
CREEP_SPEED_MS = 1.2
CREEP_START_M = 12.0
COMFORT_BRAKE = 2.2
HARD_BRAKE = 3.2
YELLOW_COMFORT_BRAKE = 2.6
YELLOW_GO_TTC_S = 1.1
LEAD_STOP_GAP_M = 6.0
PLANNER_DT_S = 0.05
COMFORT_JERK = 2.2
RELEASE_JERK = 1.8
EMERGENCY_JERK = 3.4
TRAFFIC_MIN_BRAKE = 1.55
LIGHT_BRAKE_START = 1.0  # m/s^2 needed to stop at the line before the overlay joins in. Until then the driving model leads.
LIGHT_BRAKE_END = 0.3
LINE_CROSSED_M = 2.0  # closer than this while rolling, the car is already over the line
LINE_CROSSED_V = 1.5
LINE_REACHED_M = 0.8  # the same, once it is braking for this line
CRAWL_V = 3.0
STOCK_HANDLED = frozenset(("follow_gap", "stationary_lead", "model_should_stop", "debris"))  # the stock planner already does these
LIGHT_HOLD_S = 1.4
STOP_SIGN_DWELL_S = 0.65
TRAFFIC_DETECT_M = 95.0
JUNCTION_SLOW_M = 120.0
PED_CORRIDOR_M = 4.0
NARROW_ROAD_EDGE_M = 2.4
DOUBLE_PARK_OFFSET_M = 0.35
FOLLOW_CHILL_S = 1.80
FOLLOW_STANDARD_S = 1.45
FOLLOW_HURRY_S = 1.25
WEATHER_RAIN_CAP_KPH = 80.0
WEATHER_FOG_CAP_KPH = 60.0
WEATHER_NIGHT_FACTOR = 0.92
SCHOOL_BUS_CAP_KPH = 30.0
EMERGENCY_SLOW_KPH = 40.0
CAP_BRAKE = 2.0  # for an exit or a turn
LIMIT_BRAKE = 1.2  # for a lower speed limit, rain or fog: nothing ahead needs more
GENTLE_BRAKE = 0.8  # for a siren or a poor view: nobody behind should be surprised
MRM_DECEL = -1.2
MRM_RELEASE_S = 2.0  # attentive for this long ends the slowdown
CONE_SLOW_KPH = 50.0
POTHOLE_SLOW_KPH = 40.0


class SpeedProfile(IntEnum):
  CHILL = 0
  STANDARD = 1
  HURRY = 2


class TrafficLight(IntEnum):
  NONE = 0
  RED = 1
  GREEN = 2
  YELLOW = 3


def clip_accel(a: float, a_min: float = TESLA_ACCEL_MIN, a_max: float = TESLA_ACCEL_MAX) -> float:
  if not math.isfinite(a):
    return 0.0
  return float(min(a_max, max(a_min, a)))


def stopping_accel(v_ego: float, distance_m: float, stop_gap_m: float = STOP_LINE_HOLD_M,
                   comfort: float = COMFORT_BRAKE) -> float:
  """Constant-decel to stop `stop_gap_m` before a point `distance_m` ahead."""
  if not math.isfinite(v_ego) or not math.isfinite(distance_m):
    return 0.0
  remain = distance_m - stop_gap_m
  if remain <= 0.15:
    # Already at the hold point: settle, do not slam the Tesla floor.
    if v_ego > 1.4:
      return clip_accel(-min(HARD_BRAKE, max(comfort, v_ego * 1.6)), TESLA_ACCEL_MIN, 0.0)
    return -0.9 if v_ego > 0.25 else 0.0
  a = -(v_ego * v_ego) / (2.0 * remain)
  # Prefer a comfort stop. Only ask for more brake when the remaining gap needs it.
  if a < -comfort:
    a = max(a, TESLA_ACCEL_MIN)
  return clip_accel(a, TESLA_ACCEL_MIN, 0.0)


def required_stop_decel(v_ego: float, distance_m: float, stop_gap_m: float = STOP_LINE_HOLD_M) -> float:
  remain = distance_m - stop_gap_m
  if remain <= 0.2:
    return 99.0 if v_ego > 0.4 else 0.0
  return (v_ego * v_ego) / (2.0 * remain)


def light_stop_accel(v_ego: float, stop_m: float, braking: bool) -> float | None:
  """Braking for a red light, or None while there is time or once the car is over the line.

  On recorded Tesla drives the driving model starts for a red 60 to 100 m out at 0.5 to 1.5 m/s^2 and stops well. A fixed
  minimum on top of that braked harder and stopped short, so this asks only for what the distance needs. It lets go again
  when the car has slowed too much too early, or it would crawl the rest of the way behind a queue that moves up.
  """
  if v_ego > LINE_CROSSED_V and stop_m < (LINE_REACHED_M if braking else LINE_CROSSED_M):
    return None
  to_line = v_ego * v_ego / (2.0 * max(stop_m - 0.5, 0.5))
  if stop_m - STOP_LINE_HOLD_M <= 0.2:
    return clip_accel(-max(0.9, to_line), -HARD_BRAKE, 0.0) if v_ego > 0.25 else 0.0
  if required_stop_decel(v_ego, stop_m) < (LIGHT_BRAKE_END if braking else LIGHT_BRAKE_START):
    return None
  a = stopping_accel(v_ego, stop_m, comfort=COMFORT_BRAKE)
  # Rolling up slowly, the hold point is only a comfort target: no hard braking for it while the line is still ahead.
  return max(a, -max(COMFORT_BRAKE, to_line)) if v_ego < CRAWL_V else a


def yellow_should_stop(v_ego: float, stop_m: float) -> bool:
  """Conservative yellow: stop whenever a comfort-to-firm stop still fits."""
  if not math.isfinite(stop_m):
    return True
  a_req = required_stop_decel(v_ego, stop_m)
  if a_req <= YELLOW_COMFORT_BRAKE:
    return True
  ttc = stop_m / max(v_ego, 0.1)
  # Proceed only when already committed and a stop would be harsh.
  if a_req > HARD_BRAKE and ttc < YELLOW_GO_TTC_S and stop_m < 9.0 and v_ego > 7.0:
    return False
  return True


def jerk_limit(a_cmd: float, a_prev: float, dt: float, jerk: float) -> float:
  if not math.isfinite(a_cmd):
    return a_cmd
  if not math.isfinite(a_prev):
    a_prev = 0.0
  step = max(0.05, jerk) * max(dt, 1e-3)
  return float(min(a_prev + step, max(a_prev - step, a_cmd)))


def decode_traffic_light(raw: Any) -> int:
  try:
    v = int(raw)
  except (TypeError, ValueError):
    return TL_NONE
  if v in (TL_NONE, TL_RED, TL_GREEN, TL_YELLOW):
    return v
  return TL_NONE


def decode_stop_line_m(raw: Any) -> float:
  try:
    d = float(raw)
  except (TypeError, ValueError):
    return float("inf")
  if not math.isfinite(d) or d <= 0.0 or d >= STOP_LINE_INVALID_M:
    return float("inf")
  return d


def profile_follow_s(profile: int, follow_override_s: float = 0.0) -> float:
  if follow_override_s and math.isfinite(follow_override_s) and follow_override_s > 0.5:
    return float(min(2.6, max(1.0, follow_override_s)))
  if profile == SpeedProfile.CHILL:
    return FOLLOW_CHILL_S
  if profile == SpeedProfile.HURRY:
    return FOLLOW_HURRY_S
  return FOLLOW_STANDARD_S


def profile_accel_max(profile: int) -> float:
  if profile == SpeedProfile.CHILL:
    return 1.2
  if profile == SpeedProfile.HURRY:
    return TESLA_ACCEL_MAX
  return 1.6


def weather_speed_cap_kph(
  *,
  wipers_active: bool,
  fog: bool,
  sand: bool,
  night: bool,
  posted_kph: float,
) -> float:
  cap = posted_kph if posted_kph > 0.0 else 140.0
  if fog or sand:
    cap = min(cap, WEATHER_FOG_CAP_KPH)
  elif wipers_active:
    cap = min(cap, WEATHER_RAIN_CAP_KPH)
  if night:
    cap = min(cap, cap * WEATHER_NIGHT_FACTOR if cap > 0 else cap)
  return float(cap)


def auto_max_speed_kph(posted_kph: float, profile: int, weather_cap_kph: float) -> float:
  """Auto max speed: posted limit, weather cap, and profile offset (never above posted)."""
  base = posted_kph if posted_kph > 0.0 else 0.0
  if weather_cap_kph > 0.0:
    base = min(base, weather_cap_kph) if base > 0.0 else weather_cap_kph
  if base <= 0.0:
    return 0.0
  if profile == SpeedProfile.CHILL:
    return max(20.0, base - 5.0) if base >= 40.0 else base
  return base


@dataclass
class FSDInputs:
  stock_plan: bool = False  # the stock planner runs too and follows leads itself
  v_ego: float = 0.0
  a_ego: float = 0.0
  standstill: bool = False
  long_active: bool = False
  lat_active: bool = False
  gas_pressed: bool = False
  brake_pressed: bool = False
  left_blinker: bool = False
  right_blinker: bool = False
  left_blindspot: bool = False
  right_blindspot: bool = False
  traffic_light: int = TL_NONE
  stop_line_m: float = float("inf")
  lead_present: bool = False
  lead_d_rel: float = float("inf")
  lead_v: float = 0.0
  lead_stationary: bool = False
  model_should_stop: bool = False
  model_desired_accel: float = 0.0
  v_cruise: float = 0.0
  posted_limit_kph: float = 0.0
  wipers_active: bool = False
  fog: bool = False
  view: View = View.good  # how well the road camera sees
  sand: bool = False
  night: bool = False
  school_zone: bool = False
  school_zone_kph: float = 30.0
  school_bus: bool = False
  give_way: bool = False
  stop_sign: bool = False
  roundabout: bool = False
  roundabout_left_occupied: bool = False
  roundabout_a_max: float = float("inf")  # from RoundaboutMonitor
  roundabout_should_stop: bool = False
  roundabout_advisory: str = ""
  pedestrian_in_path: bool = False
  cyclist_in_path: bool = False
  animal_in_path: bool = False
  cone_in_path: bool = False
  debris_in_path: bool = False
  pothole: bool = False
  roadworks: bool = False
  emergency_vehicle: bool = False
  siren: bool = False  # heard, from any direction
  hazards_ahead: bool = False
  das_fcw: bool = False
  das_side_left: bool = False
  das_side_right: bool = False
  das_cross_left: bool = False
  das_cross_right: bool = False
  lead_two_present: bool = False
  lead_two_d_rel: float = float("inf")
  lead_two_v: float = 0.0
  side_cam_left_threat: bool = False
  side_cam_right_threat: bool = False
  stalk_left: bool = False
  stalk_right: bool = False
  double_parked: bool = False
  double_parked_side: str = ""  # "left" or "right"
  oncoming_narrow: bool = False
  left_road_edge_m: float = float("inf")
  right_road_edge_m: float = float("inf")
  merge: bool = False
  left_known: bool = True  # Tesla's blind spot warning is arriving
  right_known: bool = True
  tesla_lane_left: bool = True  # Tesla sees a lane there that it could use
  front_left: FrontCar | None = None  # the next car ahead in the lane to the left
  front_right: FrontCar | None = None
  front_measured: bool = False  # the object detector is running
  lane_end_m: float = float("inf")  # our lane ends in this distance
  toll_gantry: bool = False
  no_lane_change_zone: bool = False
  nav_desire: str = "none"  # none, turnLeft, turnRight, keepLeft, keepRight, laneChangeLeft, laneChangeRight
  nav_maneuver_m: float = float("inf")
  nav_maneuver_type: str = ""
  nav_modifier: str = ""
  nav_lanes: tuple[Lane, ...] = ()
  nav_lane_left_ok: bool = True  # neighbor space is wide enough to be a lane, not a shoulder
  nav_lane_right_ok: bool = True
  lane_change_active: bool = False
  driver_steer: str = "none"  # side the driver is pushing the wheel towards
  t_s: float = float("nan")  # planner clock, falls back to one 20 Hz step per update
  map_v_cap_kph: float = 0.0
  map_incident: str = ""
  map_camera_ahead: bool = False
  map_advisory: str = ""
  map_lane_desire: str = "none"
  unprotected_turn: bool = False
  u_turn: bool = False
  dm_no_response: bool = False
  lane_to_left: bool = False
  lane_to_right: bool = False
  slower_lead: bool = False
  gear_drive: bool = True
  in_park: bool = False
  personality_follow_s: float = FOLLOW_STANDARD_S


@dataclass
class FSDOutputs:
  a_target: float = 0.0
  should_stop: bool = False
  v_cap_ms: float = float("inf")
  desire: str = "none"
  allow_lane_change_left: bool = True
  allow_lane_change_right: bool = True
  auto_lane_change: str = "none"  # executed LC only when indicator is on
  proposed_lane_change: str = "none"  # announced, waiting for stalk
  indicator_is_for_route: bool = False  # an indicator now means an exit, a turn or a roundabout, so it must not start a change by itself
  lane_change_chime: bool = False
  lateral_offset_m: float = 0.0
  green_chime: bool = False
  creep: bool = False
  mrm_active: bool = False
  advisory: str = ""
  light_stop_line_m: float = float("inf")  # of a traffic light that shows a color
  follow_s: float = FOLLOW_STANDARD_S
  accel_max: float = TESLA_ACCEL_MAX
  nav_phase: str = "idle"
  hold_indicator: bool = False  # no gap, or nobody knows: the indicator alone must not start a change
  reasons: list[str] = field(default_factory=list)


@dataclass
class FSDPlanner:
  """Stateful FSD overlay. Call update() at planner rate (~20 Hz)."""

  profile: int = SpeedProfile.STANDARD
  follow_override_s: float = 0.0
  enable_traffic: bool = True
  enable_yield: bool = True
  enable_auto_lc: bool = True
  enable_nav: bool = True
  enable_vru: bool = True
  enable_construction: bool = True
  enable_weather: bool = True
  enable_mrm: bool = True
  enable_speed_profile: bool = True
  enable_school: bool = True
  enable_merge: bool = True
  enable_narrow: bool = True
  enable_pass_around: bool = True
  enable_emergency: bool = True
  enable_toll: bool = True
  enable_hazards: bool = True
  _prev_light: int = TL_NONE
  _held_stop: bool = False
  _light_braking: bool = False
  _green_chime_armed: bool = False
  _mrm_latched: bool = False
  _attentive_s: float = 0.0
  _prev_proposal: str = "none"
  _a_prev: float = 0.0
  _capped: bool = False
  _held_light: int = TL_NONE
  _light_age_s: float = 0.0
  _held_stop_m: float = float("inf")
  _stop_dwell_s: float = 0.0
  _stop_sign_done: bool = False
  _nav_lanes: NavLaneChangePlanner = field(default_factory=NavLaneChangePlanner)
  _t: float = 0.0
  _overtake_lane: Steady = field(default_factory=lambda: Steady(OVERTAKE_LANE_CONFIRM_S, 0.0))
  _overtake_after: float = -math.inf
  _gap: GapChooser = field(default_factory=GapChooser)
  _siren: SirenSlowdown = field(default_factory=SirenSlowdown)

  def reset(self) -> None:
    self._siren = SirenSlowdown()
    self._prev_light = TL_NONE
    self._held_stop = False
    self._light_braking = False
    self._green_chime_armed = False
    self._mrm_latched = False
    self._prev_proposal = "none"
    self._a_prev = 0.0
    self._held_light = TL_NONE
    self._light_age_s = 0.0
    self._held_stop_m = float("inf")
    self._stop_dwell_s = 0.0
    self._stop_sign_done = False
    self._nav_lanes.reset()
    self._overtake_lane = Steady(OVERTAKE_LANE_CONFIRM_S, 0.0)
    self._overtake_after = -math.inf
    self._gap.reset()

  def _plan_nav_lanes(self, inp: FSDInputs, v: float):
    return self._nav_lanes.update(NavLaneInputs(
      t=self._t, v_ego=v,
      maneuver_type=inp.nav_maneuver_type, modifier=inp.nav_modifier, desire=inp.nav_desire,
      distance_m=inp.nav_maneuver_m, lanes=inp.nav_lanes,
      lane_left=inp.lane_to_left and inp.nav_lane_left_ok,
      lane_right=inp.lane_to_right and inp.nav_lane_right_ok,
      left_occupied=inp.left_blindspot or inp.side_cam_left_threat or inp.das_side_left,
      right_occupied=inp.right_blindspot or inp.side_cam_right_threat or inp.das_side_right,
      no_lane_change=inp.no_lane_change_zone or (self.enable_toll and inp.toll_gantry),
      left_indicator=inp.left_blinker or inp.stalk_left,
      right_indicator=inp.right_blinker or inp.stalk_right,
      driver_steer=inp.driver_steer, lane_change_active=inp.lane_change_active,
    ))

  def _choose_gap(self, inp: FSDInputs, out: FSDOutputs, v: float, nav_proposed: bool, a_candidates: list[tuple[float, str]]) -> None:
    left, right = bool(inp.left_blinker or inp.stalk_left), bool(inp.right_blinker or inp.stalk_right)
    side = "left" if left and not right else "right" if right and not left else "none"
    for_exit = out.proposed_lane_change == "none" and (out.nav_phase != "idle" or out.desire != "none" or inp.roundabout)
    there = (inp.lane_to_left and inp.nav_lane_left_ok) if side == "left" else (inp.lane_to_right and inp.nav_lane_right_ok)
    if for_exit or not (there or inp.lane_change_active):
      side = "none"  # the indicator is for a turn, an exit or the edge of the road
    on_left = side == "left"
    plan = self._gap.update(GapInputs(
      dt=PLANNER_DT_S, v_ego=v, a_ego=inp.a_ego, v_want=min(inp.v_cruise or v, out.v_cap_ms), indicator=side,
      occupied=(inp.left_blindspot or inp.side_cam_left_threat) if on_left else (inp.right_blindspot or inp.side_cam_right_threat),
      known=inp.left_known if on_left else inp.right_known,
      front=inp.front_left if on_left else inp.front_right, front_measured=inp.front_measured,
      speed_limit=inp.posted_limit_kph * KPH_TO_MS, lane_end_m=inp.lane_end_m if self.enable_merge else math.inf,
      must_move=nav_proposed or (self.enable_merge and inp.merge), changing=inp.lane_change_active,
    ))
    if plan.hold:
      out.hold_indicator = True
      out.proposed_lane_change = out.auto_lane_change = "none"
      if out.desire in ("laneChangeLeft", "laneChangeRight"):
        out.desire = "none"
      out.lane_change_chime = False
      out.advisory = plan.advisory
    if math.isfinite(plan.a_max):
      a_candidates.append((clip_accel(plan.a_max), "match_gap"))

  def on_disengage(self) -> None:
    """The driver has taken over. A stop that was under way must not come back when they engage again."""
    self._mrm_latched = False
    self._a_prev = 0.0

  def update(self, inp: FSDInputs) -> FSDOutputs:
    out = FSDOutputs()
    self._t = inp.t_s if math.isfinite(inp.t_s) else self._t + 0.05
    v = max(0.0, float(inp.v_ego) if math.isfinite(inp.v_ego) else 0.0)
    a_candidates: list[tuple[float, str]] = []

    follow_s = profile_follow_s(self.profile, self.follow_override_s) if self.enable_speed_profile else inp.personality_follow_s
    out.follow_s = follow_s
    out.accel_max = profile_accel_max(self.profile) if self.enable_speed_profile else TESLA_ACCEL_MAX

    # Limits, weather and turns are known in advance, so slowing for them stays gentle. A hazard may need more.
    hazard = bool(
      inp.school_bus or inp.cone_in_path or inp.debris_in_path or inp.pothole
      or inp.emergency_vehicle or inp.hazards_ahead or inp.double_parked or inp.oncoming_narrow or inp.roundabout_left_occupied
      or inp.das_fcw
    )
    cap_accel_min = TESLA_ACCEL_MIN if hazard else -CAP_BRAKE
    gentle_cap = float("inf")

    weather_cap = 0.0
    if self.enable_weather:
      weather_cap = weather_speed_cap_kph(
        wipers_active=inp.wipers_active, fog=inp.fog, sand=inp.sand, night=inp.night,
        posted_kph=inp.posted_limit_kph,
      )
    auto_max = auto_max_speed_kph(inp.posted_limit_kph, self.profile, weather_cap) if self.enable_speed_profile or self.enable_weather else 0.0
    if auto_max > 0.0:
      out.v_cap_ms = min(out.v_cap_ms, auto_max * KPH_TO_MS)
      if v > auto_max * KPH_TO_MS + 0.4:
        a_auto = clip_accel((auto_max * KPH_TO_MS - v) * 0.4, -LIMIT_BRAKE, 0.0)
        if inp.map_v_cap_kph > 0.0 and not (inp.model_should_stop or inp.lead_present or inp.das_fcw):
          a_auto = max(a_auto, -0.8)
        a_candidates.append((a_auto, "auto_max_speed"))

    if self.enable_weather and inp.view != View.good:
      view_cap = CAP_KPH[inp.view] * KPH_TO_MS
      gentle_cap = min(gentle_cap, view_cap)
      out.v_cap_ms = min(out.v_cap_ms, view_cap)
      out.advisory = out.advisory or "Poor visibility"

    # Map fusion may lower set speed. Comfort-only: never hard-brake from map data.
    map_only = False
    if inp.map_v_cap_kph > 0.0:
      map_cap_ms = inp.map_v_cap_kph * KPH_TO_MS
      out.v_cap_ms = min(out.v_cap_ms, map_cap_ms)
      if v > map_cap_ms + 0.4:
        a_candidates.append((clip_accel((map_cap_ms - v) * 0.35, -0.8, 0.0), "map_speed_cap"))
        map_only = True
      if inp.map_advisory:
        out.advisory = out.advisory or inp.map_advisory
    if inp.map_camera_ahead:
      out.advisory = out.advisory or "Speed camera ahead"
    if inp.map_incident:
      out.advisory = out.advisory or f"{inp.map_incident} ahead"
      if inp.map_incident in ("pothole", "roadworks", "hazard", "accident", "object", "closure"):
        slow = 25.0 if inp.map_incident == "closure" else 40.0
        out.v_cap_ms = min(out.v_cap_ms, slow * KPH_TO_MS)
        map_only = True

    # --- Traffic lights / stop lines (DAS_road) ---
    light = decode_traffic_light(inp.traffic_light)
    stop_m = decode_stop_line_m(inp.stop_line_m) if math.isfinite(inp.stop_line_m) else float("inf")

    # Hold the last Tesla DAS light / stop line across brief occlusions.
    if light != TL_NONE:
      self._held_light = light
      self._light_age_s = 0.0
    elif self._held_light in (TL_RED, TL_YELLOW, TL_GREEN) and self._light_age_s < LIGHT_HOLD_S:
      light = self._held_light
      self._light_age_s += PLANNER_DT_S
    else:
      self._light_age_s += PLANNER_DT_S
      if self._light_age_s >= LIGHT_HOLD_S:
        self._held_light = TL_NONE
    if math.isfinite(stop_m):
      self._held_stop_m = stop_m
    elif math.isfinite(self._held_stop_m) and self._held_stop:
      self._held_stop_m = max(0.0, self._held_stop_m - v * PLANNER_DT_S)
      stop_m = self._held_stop_m

    if light != TL_NONE:
      out.light_stop_line_m = stop_m

    green_chime = False
    if self.enable_traffic:
      must_stop_light = False
      if light not in (TL_RED, TL_YELLOW):
        self._light_braking = False
      if light == TL_RED and math.isfinite(stop_m) and stop_m < TRAFFIC_DETECT_M:
        must_stop_light = True
      elif light == TL_YELLOW and math.isfinite(stop_m) and stop_m < TRAFFIC_DETECT_M:
        must_stop_light = yellow_should_stop(v, stop_m)
      if must_stop_light:
        a_stop = light_stop_accel(v, stop_m, self._light_braking)
        self._light_braking = a_stop is not None
        if a_stop is not None:
          a_candidates.append((a_stop, "traffic_light_stop"))
        self._held_stop = True
        self._green_chime_armed = True
        if STOP_LINE_HOLD_M + 2.0 < stop_m < CREEP_START_M and v < CREEP_SPEED_MS + 0.4 and v > 0.15:
          out.creep = True
          a_candidates.append((clip_accel(0.35, 0.0, 0.5), "traffic_creep"))
        if stop_m <= STOP_LINE_HOLD_M + 2.5 and not (a_stop is None and stop_m < LINE_CROSSED_M and v > LINE_CROSSED_V):
          out.creep = False
          a_candidates.append((0.0 if v < 0.25 else -0.9, "traffic_light_stop"))
          if v < 0.45:
            out.should_stop = True
        out.advisory = out.advisory or ("Yellow light: stopping" if light == TL_YELLOW else "Red light")
      elif light == TL_GREEN:
        self._held_stop = False
        self._held_stop_m = float("inf")
      if light == TL_GREEN and self._green_chime_armed and (inp.standstill or v < 1.0):
        green_chime = True
        self._green_chime_armed = False
        self._held_stop = False
      if light == TL_NONE and self._prev_light == TL_GREEN:
        self._held_stop = False
      # Experimental-mode e2e already slows for lights / stop signs via shouldStop.
      # Use it as a backup when DAS is late, occluded, or silent.
      if inp.model_should_stop and light != TL_GREEN:
        dist = stop_m if math.isfinite(stop_m) else max(10.0, v * 2.2)
        a_e2e = stopping_accel(v, dist, comfort=COMFORT_BRAKE)
        if v > 2.0:
          a_e2e = min(a_e2e, -TRAFFIC_MIN_BRAKE)
        if math.isfinite(inp.model_desired_accel) and inp.model_desired_accel < -0.05:
          a_e2e = min(a_e2e, float(inp.model_desired_accel))
        a_candidates.append((a_e2e, "model_should_stop"))
        if v < 0.4:
          out.should_stop = True
    out.green_chime = green_chime
    self._prev_light = light

    # --- Stop / yield signs ---
    if self.enable_yield:
      if inp.stop_sign and not self._stop_sign_done:
        dist = stop_m if math.isfinite(stop_m) else 18.0
        a_ss = stopping_accel(v, dist)
        if v > 2.0:
          a_ss = min(a_ss, -TRAFFIC_MIN_BRAKE)
        elif v > 0.25 and dist < 32.0:
          a_ss = min(a_ss, -1.05)
        a_candidates.append((a_ss, "stop_sign"))
        if dist <= STOP_LINE_HOLD_M + 3.0:
          a_candidates.append((0.0 if v < 0.25 else -1.1, "stop_sign"))
        if v < 0.45 and dist <= STOP_LINE_HOLD_M + 3.0:
          self._stop_dwell_s += PLANNER_DT_S
          out.should_stop = True
          self._held_stop = True
          if self._stop_dwell_s >= STOP_SIGN_DWELL_S and not (inp.lead_present and inp.lead_d_rel < 8.0):
            self._stop_sign_done = True
            out.should_stop = False
        out.advisory = out.advisory or "Stop sign"
      elif not inp.stop_sign:
        self._stop_dwell_s = 0.0
        self._stop_sign_done = False
      if inp.stop_sign and self._stop_sign_done:
        pass
      elif inp.give_way or (inp.roundabout and inp.roundabout_left_occupied):
        dist = stop_m if math.isfinite(stop_m) else (12.0 if inp.roundabout else 16.0)
        # Yield: slow, stop only if conflict remains close
        a_yield = stopping_accel(v, dist, stop_gap_m=5.0, comfort=1.8)
        if inp.roundabout_left_occupied or inp.give_way:
          a_candidates.append((min(a_yield, -0.6 if v > 4.0 else a_yield), "yield"))
          out.advisory = "Yield"
        if inp.roundabout:
          out.v_cap_ms = min(out.v_cap_ms, 25.0 * KPH_TO_MS)
          out.advisory = "Roundabout: yield to traffic from the left"

      if inp.roundabout:
        # Smooth approach cap for every mapped roundabout, route or not. Comfort-bounded like other map-only caps.
        out.v_cap_ms = min(out.v_cap_ms, ROUNDABOUT_APPROACH_CAP_KPH * KPH_TO_MS)
        map_only = True
        out.advisory = out.advisory or "Roundabout ahead: slow and give way to the left"
      if math.isfinite(inp.roundabout_a_max):
        # Map points cannot tell an entry from a flyover, so roundabout braking from the map stays gentle.
        a_candidates.append((max(clip_accel(inp.roundabout_a_max), ROUNDABOUT_DECEL_FLOOR), "roundabout"))
      if inp.roundabout_advisory:
        out.should_stop = out.should_stop or inp.roundabout_should_stop
        out.advisory = inp.roundabout_advisory

    # --- VRU / animals ---
    if self.enable_vru and (inp.pedestrian_in_path or inp.cyclist_in_path or inp.animal_in_path):
      dist = inp.lead_d_rel if inp.lead_present else 20.0
      a_candidates.append((stopping_accel(v, dist, stop_gap_m=5.0, comfort=HARD_BRAKE), "vru_stop"))
      out.should_stop = out.should_stop or v < 0.5
      out.advisory = "Vulnerable road user"

    # --- Lead follow with profile gap ---
    if inp.lead_present and math.isfinite(inp.lead_d_rel):
      desired_gap = LEAD_STOP_GAP_M + follow_s * v
      if inp.lead_d_rel < desired_gap:
        closing = v - max(0.0, inp.lead_v)
        a_follow = clip_accel(-max(0.0, closing) * 0.6 - max(0.0, desired_gap - inp.lead_d_rel) * 0.15, TESLA_ACCEL_MIN, 0.0)
        a_candidates.append((a_follow, "follow_gap"))
      if inp.lead_stationary and inp.lead_d_rel < 40.0:
        a_candidates.append((stopping_accel(v, inp.lead_d_rel, stop_gap_m=LEAD_STOP_GAP_M), "stationary_lead"))

    # --- School zone / bus ---
    if self.enable_school:
      if inp.school_zone:
        out.v_cap_ms = min(out.v_cap_ms, inp.school_zone_kph * KPH_TO_MS)
        map_only = True  # the zone edge is a circle on a map, so slow gently
        out.advisory = out.advisory or f"School zone {inp.school_zone_kph:.0f} km/h"
      if inp.school_bus:
        out.v_cap_ms = min(out.v_cap_ms, SCHOOL_BUS_CAP_KPH * KPH_TO_MS)
        a_candidates.append((stopping_accel(v, inp.lead_d_rel if inp.lead_present else 25.0, stop_gap_m=12.0), "school_bus"))
        out.advisory = "School bus"

    # --- Construction / cones / debris / potholes ---
    if self.enable_construction:
      if inp.cone_in_path or inp.debris_in_path:
        out.v_cap_ms = min(out.v_cap_ms, CONE_SLOW_KPH * KPH_TO_MS)
        if inp.debris_in_path:
          a_candidates.append((stopping_accel(v, 22.0, stop_gap_m=8.0), "debris"))
        out.advisory = "Construction" if inp.cone_in_path else "Debris"
        # Prefer pass-around if a lane is free
        if self.enable_auto_lc and inp.lane_to_left and not inp.left_blindspot and not inp.no_lane_change_zone:
          out.proposed_lane_change = "left"
        elif self.enable_auto_lc and inp.lane_to_right and not inp.right_blindspot and not inp.no_lane_change_zone:
          out.proposed_lane_change = "right"
      elif inp.roadworks:
        out.advisory = out.advisory or "Roadworks"
      if inp.pothole:
        out.v_cap_ms = min(out.v_cap_ms, POTHOLE_SLOW_KPH * KPH_TO_MS)
        out.advisory = out.advisory or "Road defect"

    # --- Emergency vehicles / hazards ahead ---
    emergency = inp.emergency_vehicle
    # DAS has no siren class. Treat a fast closer behind/alongside plus side warning as EV-like yield.
    if inp.das_side_left and inp.left_blindspot and inp.lead_two_present and inp.lead_two_v > v + 4.0:
      emergency = True
    if inp.das_side_right and inp.right_blindspot and inp.lead_two_present and inp.lead_two_v > v + 4.0:
      emergency = True
    if inp.side_cam_left_threat and inp.left_blindspot and inp.das_fcw:
      emergency = True
    if self.enable_emergency and emergency:
      out.v_cap_ms = min(out.v_cap_ms, EMERGENCY_SLOW_KPH * KPH_TO_MS)
      out.advisory = "Emergency vehicle: yield and pull over when safe"
      if inp.lane_to_right and not inp.right_blindspot and not inp.das_side_right and not inp.side_cam_right_threat:
        out.proposed_lane_change = "right"
        out.lateral_offset_m = 0.3
      else:
        a_candidates.append((clip_accel(-1.0, TESLA_ACCEL_MIN, 0.0), "emergency_yield"))
    siren_cap = self._siren.update(self.enable_emergency and inp.siren, v, inp.gas_pressed, self._t)
    gentle_cap = min(gentle_cap, siren_cap)
    out.v_cap_ms = min(out.v_cap_ms, siren_cap)
    if self.enable_emergency and inp.siren:
      out.advisory = out.advisory or "Siren heard: make way when safe"
    if self.enable_hazards and inp.hazards_ahead:
      out.v_cap_ms = min(out.v_cap_ms, max(20.0, (v / KPH_TO_MS) - 15.0) * KPH_TO_MS)
      a_candidates.append((clip_accel(-0.8, TESLA_ACCEL_MIN, 0.0), "hazards_ahead"))
      out.advisory = out.advisory or "Hazard lights ahead"

    # --- Double-parked pass-around ---
    if self.enable_pass_around and inp.double_parked:
      side = inp.double_parked_side or "right"
      if side == "right" and inp.lane_to_left and not inp.left_blindspot:
        out.proposed_lane_change = "left"
      elif side == "left" and inp.lane_to_right and not inp.right_blindspot:
        out.proposed_lane_change = "right"
      else:
        # Nudge away inside the lane, stay within road edges
        out.lateral_offset_m = DOUBLE_PARK_OFFSET_M if side == "right" else -DOUBLE_PARK_OFFSET_M
        out.v_cap_ms = min(out.v_cap_ms, 25.0 * KPH_TO_MS)
      out.advisory = "Pass around stopped vehicle"

    # --- Narrow road with oncoming traffic ---
    if self.enable_narrow and inp.oncoming_narrow:
      out.v_cap_ms = min(out.v_cap_ms, 30.0 * KPH_TO_MS)
      # Keep right: positive offset is left in some conventions; here + = shift left, so keep right is negative
      out.lateral_offset_m = -0.20
      a_candidates.append((clip_accel(-0.5, TESLA_ACCEL_MIN, 0.0), "narrow_oncoming"))
      out.advisory = "Narrow road: keep right"
    if self.enable_narrow:
      if math.isfinite(inp.left_road_edge_m) and inp.left_road_edge_m < NARROW_ROAD_EDGE_M:
        out.lateral_offset_m = min(out.lateral_offset_m, -0.10)
      if math.isfinite(inp.right_road_edge_m) and inp.right_road_edge_m < NARROW_ROAD_EDGE_M:
        out.lateral_offset_m = max(out.lateral_offset_m, 0.10)

    # --- Merge / zipper ---
    if self.enable_merge and inp.merge:
      # Joining slower than the traffic is dangerous, but so is speeding up towards a car ahead that nothing measures.
      if not inp.front_measured:
        out.v_cap_ms = min(out.v_cap_ms, max(30.0, (inp.posted_limit_kph or 80.0) - MERGE_BELOW_LIMIT_KPH) * KPH_TO_MS)
      out.advisory = out.advisory or "Merge"
    if self.enable_merge and self.enable_auto_lc and math.isfinite(inp.lane_end_m) and out.proposed_lane_change == "none":
      side = "left" if inp.lane_to_left and inp.nav_lane_left_ok else "right" if inp.lane_to_right and inp.nav_lane_right_ok else "none"
      if side != "none" and (inp.left_known if side == "left" else inp.right_known):
        out.proposed_lane_change = side

    # --- Toll (Salik/Darb gantry-free): hold lane, no stop ---
    if self.enable_toll and inp.toll_gantry:
      out.allow_lane_change_left = False
      out.allow_lane_change_right = False
      out.advisory = out.advisory or "Toll gantry: hold lane"

    if inp.no_lane_change_zone:
      out.allow_lane_change_left = False
      out.allow_lane_change_right = False

    # --- Navigation desires / lane selection / turns ---
    nav_desire = inp.nav_desire
    route_nav = bool(self.enable_nav and nav_desire and nav_desire != "none") or bool(self.enable_nav and inp.nav_lanes)
    nav = self._plan_nav_lanes(inp, v) if route_nav else None
    nav_proposed = False
    if nav is not None:
      out.nav_phase = nav.phase.value
      out.desire = nav.desire
      out.advisory = out.advisory or nav.advisory
      # Emergency, construction and pass-around proposals were made above and keep priority.
      if self.enable_auto_lc and nav.proposal != "none" and out.proposed_lane_change == "none":
        out.proposed_lane_change = nav.proposal
        nav_proposed = True
      if math.isfinite(nav.a_approach):
        # Limit only this request, so that a hazard on the way to the maneuver still gets full braking at once.
        jerk = RELEASE_JERK if nav.a_approach > self._a_prev else COMFORT_JERK
        a_candidates.append((clip_accel(jerk_limit(nav.a_approach, self._a_prev, PLANNER_DT_S, jerk)), "nav_approach"))
    else:
      self._nav_lanes.reset()
      # Lane hints from map fusion (closures) have no tracked route behind them.
      if self.enable_nav and inp.map_lane_desire and inp.map_lane_desire != "none":
        nav_desire = inp.map_lane_desire
        out.desire = nav_desire
        if nav_desire in ("turnLeft", "laneChangeLeft", "keepLeft") and inp.nav_maneuver_m < 180.0:
          if inp.lane_to_left and not inp.left_blindspot and self.enable_auto_lc and not inp.no_lane_change_zone:
            out.proposed_lane_change = "left"
        if nav_desire in ("turnRight", "laneChangeRight", "keepRight") and inp.nav_maneuver_m < 180.0:
          if inp.lane_to_right and not inp.right_blindspot and self.enable_auto_lc and not inp.no_lane_change_zone:
            out.proposed_lane_change = "right"
    if self.enable_nav and nav_desire and nav_desire != "none" and not (nav is not None and nav.missed):
      # On a tracked route nav_approach slows the car. Without one, ease down well before the junction so the turn itself
      # stays gentle. Ramps and forks have no fixed low cap.
      turning = nav_desire in ("turnLeft", "turnRight") or inp.nav_maneuver_type in ("turn", "roundabout", "exit roundabout")
      if nav is None and turning and inp.nav_maneuver_m < JUNCTION_SLOW_M:
        cap_kph = 40.0 if inp.nav_maneuver_m > 50.0 else 28.0
        if inp.unprotected_turn or inp.u_turn:
          cap_kph = min(cap_kph, 22.0 if inp.nav_maneuver_m > 35.0 else 14.0)
        out.v_cap_ms = min(out.v_cap_ms, cap_kph * KPH_TO_MS)
        if v > cap_kph * KPH_TO_MS + 0.4:
          a_junc = stopping_accel(v, max(inp.nav_maneuver_m, 8.0), stop_gap_m=4.0, comfort=1.6)
          a_candidates.append((max(a_junc, -1.45), "junction_slow"))
        out.advisory = out.advisory or "Junction ahead"
      if nav is None and inp.nav_maneuver_type in ("turn", "roundabout", "exit roundabout") and inp.nav_maneuver_m < 80.0:
        out.v_cap_ms = min(out.v_cap_ms, 30.0 * KPH_TO_MS)
      if inp.unprotected_turn and inp.nav_maneuver_m < 40.0:
        # Creep and yield to conflicting traffic from DAS cross-traffic, leads, side cams
        conflict = False
        conflict_d = 18.0
        if inp.lead_present and inp.lead_d_rel < 18.0:
          conflict = True
          conflict_d = inp.lead_d_rel
        if inp.lead_two_present and inp.lead_two_d_rel < 22.0:
          conflict = True
          conflict_d = min(conflict_d, inp.lead_two_d_rel)
        if nav_desire == "turnLeft" and (inp.das_cross_left or inp.das_side_left or inp.side_cam_left_threat):
          conflict = True
        if nav_desire == "turnRight" and (inp.das_cross_right or inp.das_side_right or inp.side_cam_right_threat):
          conflict = True
        if inp.das_fcw:
          conflict = True
        if conflict:
          a_uy = stopping_accel(v, conflict_d, stop_gap_m=6.0)
          if v > 0.3:
            a_uy = min(a_uy, -1.05)
          a_candidates.append((a_uy, "unprotected_yield"))
        else:
          out.v_cap_ms = min(out.v_cap_ms, 15.0 * KPH_TO_MS)
          out.creep = True
        out.advisory = "Unprotected turn"
      if inp.u_turn and inp.nav_maneuver_m < 50.0:
        out.v_cap_ms = min(out.v_cap_ms, 12.0 * KPH_TO_MS)
        if (inp.left_blinker or inp.stalk_left) and not (inp.right_blinker or inp.stalk_right):
          out.desire = "turnLeft"
        out.advisory = "U-turn"

    # --- Auto lane change for speed (keep-right UAE: pass on the left) ---
    route_owns_lane = nav is not None and nav.hold_other_changes
    # The driver may leave the indicator on after a change, so an offer starts the next one at once.
    # It takes a lane that is really there, and a pause to look at the new neighbor first.
    if inp.lane_change_active:
      self._overtake_after = self._t + SETTLE_S
      self._overtake_lane = Steady(OVERTAKE_LANE_CONFIRM_S, 0.0)
    overtake_ok = self._overtake_lane.update(bool(inp.lane_to_left and inp.nav_lane_left_ok), self._t) and self._t >= self._overtake_after
    if self.enable_auto_lc and out.proposed_lane_change == "none" and not inp.no_lane_change_zone and not route_owns_lane:
      if inp.slower_lead and overtake_ok and not inp.left_blindspot and inp.left_known and inp.tesla_lane_left and v > 12.0:
        out.proposed_lane_change = "left"

    # UAE law: never steer across a line unless the indicator is on.
    # Heliora announces the proposal; execution waits for the driver stalk / Tesla blinker.
    indicator_left = bool(inp.left_blinker or inp.stalk_left)
    indicator_right = bool(inp.right_blinker or inp.stalk_right)
    if out.proposed_lane_change == "left":
      if inp.left_blindspot or not out.allow_lane_change_left:
        out.proposed_lane_change = "none"
      elif indicator_left and not indicator_right:
        out.auto_lane_change = "left"
        out.desire = "laneChangeLeft"
      else:
        out.auto_lane_change = "none"
        out.advisory = "Lane change left: tap left indicator"
        out.lane_change_chime = self._prev_proposal != "left"
    elif out.proposed_lane_change == "right":
      if inp.right_blindspot or not out.allow_lane_change_right:
        out.proposed_lane_change = "none"
      elif indicator_right and not indicator_left:
        out.auto_lane_change = "right"
        out.desire = "laneChangeRight"
      else:
        out.auto_lane_change = "none"
        out.advisory = "Lane change right: tap right indicator"
        out.lane_change_chime = self._prev_proposal != "right"
    self._prev_proposal = out.proposed_lane_change
    if nav is not None and (nav_proposed or out.proposed_lane_change == "none"):
      # The route planner knows why it wants the lane and paces its own reminders.
      if nav_proposed:
        out.advisory = nav.advisory
      out.lane_change_chime = nav.chime

    # Blinker-commanded LC still blocked by BSM
    if inp.left_blinker and inp.left_blindspot:
      out.allow_lane_change_left = False
    if inp.right_blinker and inp.right_blindspot:
      out.allow_lane_change_right = False

    if self.enable_auto_lc:
      self._choose_gap(inp, out, v, nav_proposed, a_candidates)

    # --- MRM: driver unresponsive. Stock DM already sets forceDecel; reinforce slow-to-stop. ---
    if self.enable_mrm and inp.dm_no_response:
      self._mrm_latched = True
      self._attentive_s = 0.0
    elif self._mrm_latched:
      self._attentive_s += PLANNER_DT_S
      if self._attentive_s >= MRM_RELEASE_S:
        self._mrm_latched = False
    if self._mrm_latched:
      if inp.brake_pressed or inp.gas_pressed:
        self._mrm_latched = False
      else:
        out.mrm_active = True
        if v > 1.0:
          a_candidates.append((MRM_DECEL, "mrm_slow_to_stop"))
        elif v > 0.25:
          a_candidates.append((clip_accel(-1.8, TESLA_ACCEL_MIN, 0.0), "mrm_slow_to_stop"))
        else:
          a_candidates.append((0.0, "mrm_slow_to_stop"))
        out.should_stop = out.should_stop or v < 0.35
        out.advisory = "Driver unresponsive: slowing to stop"
        # Pull toward the right road edge when lateral control is active
        out.lateral_offset_m = -0.25

    # Speed cap tracking. Map-only caps stay comfort-bounded; vision/DAS may still brake harder.
    gentle = not hazard and out.v_cap_ms >= gentle_cap  # no other reason asks for a lower speed
    if gentle:
      cap_accel_min = -GENTLE_BRAKE
    if math.isfinite(out.v_cap_ms) and v > out.v_cap_ms + 0.3:
      limit_only = auto_max > 0.0 and out.v_cap_ms >= auto_max * KPH_TO_MS - 1e-3
      a_cap = clip_accel((out.v_cap_ms - v) * 0.5, -LIMIT_BRAKE if limit_only else cap_accel_min, 0.0)
      vision_or_das = bool(
        inp.model_should_stop or inp.lead_present or inp.das_fcw or inp.pedestrian_in_path
        or inp.traffic_light in (TL_RED, TL_YELLOW) or inp.stop_sign or inp.give_way
      )
      if map_only and not vision_or_das:
        a_cap = max(a_cap, -0.8)
        if inp.roundabout:
          a_candidates.append((a_cap, "roundabout"))  # jerk-limit the roundabout approach cap
          a_cap = None
      if a_cap is not None:
        a_candidates.append((a_cap, "speed_cap"))

    # Park / gear: cannot start from park through comma
    if inp.in_park or not inp.gear_drive:
      out.should_stop = True
      a_candidates.append((0.0, "not_in_drive"))

    no_change = not out.allow_lane_change_left and not out.allow_lane_change_right
    out.indicator_is_for_route = out.nav_phase != "idle" or out.desire != "none" or inp.roundabout or no_change

    if inp.stock_plan:
      a_candidates = [c for c in a_candidates if c[1] not in STOCK_HANDLED]
    if a_candidates:
      a_min, reason = min(a_candidates, key=lambda c: c[0])
      out.a_target = clip_accel(a_min)
      out.reasons = [r for _, r in a_candidates]
      # Creep can raise accel slightly while still holding a stop intent farther out
      if out.creep and v < CREEP_SPEED_MS and not out.should_stop:
        out.a_target = clip_accel(max(out.a_target, 0.35), TESLA_ACCEL_MIN, 0.6)
    else:
      # No FSD reason to change the stock plan. A zero here would clamp replay and highway cruise.
      out.a_target = float("inf")

    # Never command accel above profile max when FSD actually chose an acceleration
    if math.isfinite(out.a_target) and out.a_target > out.accel_max:
      out.a_target = out.accel_max
    if math.isfinite(out.a_target):
      trafficish = any(r in out.reasons for r in (
        "traffic_light_stop", "stop_sign", "junction_slow", "model_should_stop",
        "unprotected_yield", "traffic_creep", "yield", "roundabout",
      ))
      emergency = bool(inp.das_fcw or inp.pedestrian_in_path or "vru_stop" in out.reasons)
      if trafficish or emergency or (reason in ("speed_cap", "auto_max_speed") and not hazard):
        # Closing the last meters of a stop needs a firmer ramp than the cruise jerk.
        closing = v < 3.0 and out.a_target < -0.4
        reached_cap = reason in ("speed_cap", "auto_max_speed") and not trafficish and not emergency
        mild = out.a_target > -CAP_FADE_JERK
        if reached_cap and (gentle or mild) and not self._capped:
          self._a_prev = max(self._a_prev, inp.a_ego)  # ease off first when the car was speeding up
        jerk = EMERGENCY_JERK if emergency or closing else (RELEASE_JERK if out.a_target > self._a_prev else COMFORT_JERK)
        if reached_cap and mild and self._a_prev > 0.0:
          jerk = CAP_FADE_JERK
        out.a_target = clip_accel(jerk_limit(out.a_target, self._a_prev, PLANNER_DT_S, jerk))
      self._a_prev = out.a_target if math.isfinite(out.a_target) else self._a_prev
    else:
      # Release the last overlay brake smoothly so green lights do not step-launch.
      if self._a_prev < -0.05:
        self._a_prev = min(0.0, self._a_prev + RELEASE_JERK * PLANNER_DT_S)
      else:
        self._a_prev = 0.0
    self._capped = math.isfinite(out.a_target)
    return out


def desire_to_nav(maneuver_type: str, modifier: str) -> str:
  t = (maneuver_type or "").lower()
  m = (modifier or "").lower()
  if "uturn" in m or t == "uturn":
    return "turnLeft"
  if t in ("turn", "end of road", "fork") or "ramp" in t:
    if "left" in m:
      return "turnLeft"
    if "right" in m:
      return "turnRight"
  if "roundabout" in t or "rotary" in t:
    if "left" in m:
      return "turnLeft"
    if "right" in m:
      return "turnRight"
    return "keepRight"
  if "left" in m:
    return "keepLeft"
  if "right" in m:
    return "keepRight"
  return "none"


IMPOSSIBLE_THROUGH_COMMA = {
  "start_from_park": (
    "Panda Tesla TX whitelist is DAS_steeringControl (0x488), DAS_control (0x2b9) and "
    + "APS_eacMonitor (0x27D) only. Gear / DI_gear / park-brake messages are not TX-allowed. "
    + "Closest: remain stopped until the driver selects Drive and engages openpilot."
  ),
  "autopark": (
    "DI_autoparkState is readable, but Autopark actuation uses Tesla DAS/DI park control "
    + "that panda blocks (tesla_autopark latch disables openpilot TX). Closest: detect "
    + "autopark and stay silent; driver uses stock Autopark."
  ),
  "summon": (
    "DAS_status.DAS_summonAvailable is readable. Summon requires gear, park, and body "
    + "commands outside the panda TX list, plus Tesla phone-key authentication. Closest: "
    + "display summon availability; do not actuate."
  ),
  "actually_smart_summon": (
    "ASS is a Tesla FSD parking-lot stack with occupancy nets and gear control. comma four "
    + "cannot TX gear/park and has no Tesla ASS computer path. Closest: low-speed stop-and-go "
    + "once the driver has already placed the car in Drive on a mapped road."
  ),
  "command_hazards": (
    "DAS_hazardLightRequest lives on the vehicle bus (tesla_model3_vehicle.dbc), not the "
    + "comma party harness, and is not in the panda TX whitelist. Closest MRM: slow to a stop "
    + "with existing DM forceDecel; driver or stock Tesla may still enable hazards manually."
  ),
  "command_blinkers": (
    "UI_warning blinkers and SCCM_leftStalk are RX-only on the harness. Heliora can propose "
    + "a lane change and chime, but UAE law and this overlay require the driver indicator "
    + "before steering across a line. Closest: announce, then execute on one stalk tap."
  ),
  "drive_to_destination_unsupervised": (
    "comma four + openpilot is L2. Full FSD drive-to-destination including park-in needs "
    + "unsupervised actuation, gear, and Tesla vision computers. Closest: navigate-on-route "
    + "desires, turns, and stop-and-go while the driver supervises; stop at destination curb "
    + "when the route ends."
  ),
}
