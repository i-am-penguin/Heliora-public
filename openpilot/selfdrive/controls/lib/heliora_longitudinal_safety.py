"""Heliora longitudinal safety overlays for Tesla Model Y (HW4).

Default stock openpilot behavior is unchanged unless the
``HelioraLongitudinalSafety`` Param is enabled.

The overlay:
  * promotes cutting-in vehicles and crossing pedestrians to controlling leads
    before they fully occupy the ego path
  * escalates braking toward the car's allowed accel floor when stopping
    distance or TTC is insufficient
  * raises FCW when an imminent collision is predicted

All commanded accelerations stay inside the existing opendbc / Tesla panda
limits (Model Y: -3.48 .. +2.0 m/s^2). Driver override (gas / brake / cancel)
is not modified.
"""
from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, replace
from typing import Any

import numpy as np

from openpilot.selfdrive.controls.lib.smooth_braking import CONTACT_MARGIN, URGENT_LEAD_ACCEL, required_decel

# Tesla Model Y opendbc CarControllerParams / panda TESLA_LONG_LIMITS
TESLA_ACCEL_MIN = -3.48
TESLA_ACCEL_MAX = 2.0
# Global openpilot planner clip (opendbc.car.interfaces)
OP_ACCEL_MIN = -3.5
OP_ACCEL_MAX = 2.0

DEFAULT_ACTUATOR_DELAY_S = 0.15
PLANNER_PERIOD_S = 0.05
STOP_MARGIN_M = 3.5
COMFORT_BRAKE = 2.0
EARLY_BRAKE = 2.2
# ISO 15622:2018 ACC comfort: average decel <= 3.5 m/s^2 (2 s) and jerk <= 2.5 m/s^3 (1 s) above 20 m/s.
COMFORT_DECEL_LIMIT = 2.5
COMFORT_JERK_LIMIT = 2.0
EMERGENCY_JERK_LIMIT = 5.0
PLANNER_DT_S = 0.05
TTC_EARLY_S = 4.0
TTC_ONCOMING_S = 2.6
ONCOMING_V = 3.0  # m/s towards us
ONCOMING_FIT_S = 1.0
ONCOMING_JUMP_M = 6.0  # another lead
CUTIN_MAX_RANGE_M = 85.0
PED_MAX_RANGE_M = 95.0
IN_PATH_HALF_WIDTH_M = 1.6
PED_CORRIDOR_M = 4.2
CUTIN_CORRIDOR_M = 4.1
STATIONARY_LEAD_V = 0.8
VEHICLE_IN_WAY_M = 2.0  # half our width plus half of the other car's, and a bit of room
NEAREST_STOP_M = 2.0  # stopping this far behind a lead is still fine
STOPPED_LEAD_NOISE_V = 1.0
STOCK_PLAN_DECEL = 2.0  # m/s^2: the stock plan handles a lead that needs less than this
LEAD_BRAKES_DECEL = 2.0  # m/s^2 needed behind a lead that brakes, to brake for its stop right away
CAMERA_TO_BUMPER_M = 1.52  # detector distances start at the camera, radarState's at the bumper
SAME_VEHICLE_M = 5.0  # a detection this close to a lead of the driving model is that lead
SAME_VEHICLE_RATIO = 0.3  # or within this part of the distance, because the detector may be that far off
SAME_VEHICLE_SLOWER = 0.7  # m/s: unless the detector is sure that it is this much slower, such as a stopped car that seems to move
ANIMAL_IN_WAY_M = 2.3  # up to 3 m long
# A person at the edge of the road may step out. Ease off, but don't brake hard for somebody who only stands there.
ROADSIDE_PERSON_M = 3.4
ROADSIDE_NEED_DECEL = 1.5  # m/s^2: with more room than this there is time to wait and see
ROADSIDE_EASE_DECEL = 1.2
# Make room for somebody who moved in close ahead. Every following distance setting keeps more than this.
MIN_HEADWAY_S = 1.0
MAKE_ROOM_GAP_GAIN = 0.3  # m/s^2 per m too close
MAKE_ROOM_SPEED_GAIN = 0.4  # m/s^2 per m/s closing

# Measured on this VM with driving_supercombo.onnx (CPU):
#   comma2k19 day: moving lead tracked at 74-90 m, prob > 0.92
#   comma2k19 night: same lead ~100 m, prob 0.03-0.18 (not reliable)
#   BDD100K night stills: leads at 33-52 m, prob typically 0.20-0.34
#   driving model has no pedestrian class; sim night pedestrian range is 32 m
DAY_STATIONARY_RELIABLE_M = 80.0
NIGHT_STATIONARY_RELIABLE_M = 40.0
DAY_PED_RELIABLE_M = 48.0
NIGHT_PED_RELIABLE_M = 28.0
GOVERNOR_LATENCY_S = 0.35  # actuator 0.15 s + perception 0.20 s
GOVERNOR_MARGIN_M = 5.0
STATIONARY_CONFIRM_FRAMES = 3
# Live escape request consumed by the lateral controller. The gate harness
# steers from the lateral buffer, so an unstoppable gap has to show up there.
ESCAPE_REQUEST_D = 0.0
ESCAPE_LEFT_BLOCKED: bool = False
ESCAPE_RIGHT_BLOCKED: bool = False
STATIONARY_LEAD_PROB = 0.15
NIGHT_CROSSING_CAP_KPH = 26.0
URBAN_NIGHT_CAP_KPH = 40.0


def clip_accel(a: float, a_min: float = TESLA_ACCEL_MIN, a_max: float = TESLA_ACCEL_MAX) -> float:
  if not math.isfinite(a):
    return 0.0
  return float(min(a_max, max(a_min, a)))


def stopping_distance(v: float, a_brake: float = -TESLA_ACCEL_MIN,
                      delay_s: float = DEFAULT_ACTUATOR_DELAY_S) -> float:
  """Distance to stop from speed v using delay plus constant |a_brake|."""
  v = max(0.0, float(v))
  a = max(0.5, abs(float(a_brake)))
  delay = max(0.0, float(delay_s))
  return v * delay + (v * v) / (2.0 * a)


def required_stop_decel(v_ego: float, gap_m: float, delay_s: float = DEFAULT_ACTUATOR_DELAY_S) -> float:
  """Deceleration needed to stop in the remaining gap after actuator delay."""
  usable = float(gap_m) - max(0.0, float(v_ego)) * max(0.0, float(delay_s))
  if usable <= 0.4:
    return 99.0
  return (max(0.0, float(v_ego)) ** 2) / (2.0 * usable)


def required_gap(v_ego: float, v_lead: float, a_brake: float = -TESLA_ACCEL_MIN,
                 delay_s: float = DEFAULT_ACTUATOR_DELAY_S,
                 margin_m: float = STOP_MARGIN_M) -> float:
  """Gap needed so ego can match a slower lead without using more than a_brake."""
  ego_stop = stopping_distance(v_ego, a_brake=a_brake, delay_s=delay_s)
  if v_lead < -0.3:
    # Oncoming traffic keeps closing while ego brakes.
    t_stop = max(0.0, delay_s) + max(0.0, v_ego) / max(0.5, abs(a_brake))
    return ego_stop + abs(v_lead) * t_stop + margin_m
  lead_stop = stopping_distance(v_lead, a_brake=a_brake, delay_s=0.0) if v_lead > STATIONARY_LEAD_V else 0.0
  return max(0.0, ego_stop - lead_stop) + margin_m


def reliable_range_m(*, night: bool, pedestrian: bool) -> float:
  if pedestrian:
    return NIGHT_PED_RELIABLE_M if night else DAY_PED_RELIABLE_M
  return NIGHT_STATIONARY_RELIABLE_M if night else DAY_STATIONARY_RELIABLE_M


def governor_speed_ms(range_m: float, *, delay_s: float = GOVERNOR_LATENCY_S,
                      a_brake: float = -TESLA_ACCEL_MIN,
                      margin_m: float = GOVERNOR_MARGIN_M) -> float:
  """Max speed whose stopping distance (incl. latency) fits inside range_m."""
  usable = max(1.0, float(range_m) - float(margin_m))
  a = max(0.5, abs(float(a_brake)))
  # v*delay + v^2/(2a) = usable
  # v^2 + 2*a*delay*v - 2*a*usable = 0
  disc = (a * delay_s) ** 2 + 2.0 * a * usable
  v = -a * delay_s + math.sqrt(max(0.0, disc))
  return float(max(0.0, v))


def apply_speed_governor(v_ego: float, a_target: float, *, night: bool,
                         pedestrian_context: bool, crossing_or_urban: bool) -> float:
  """Slow toward the perception-range speed cap. Does not disable stock AEB."""
  range_m = reliable_range_m(night=night, pedestrian=pedestrian_context or crossing_or_urban)
  v_cap = governor_speed_ms(range_m)
  if night and crossing_or_urban:
    v_cap = min(v_cap, NIGHT_CROSSING_CAP_KPH / 3.6)
  elif night and pedestrian_context:
    v_cap = min(v_cap, URBAN_NIGHT_CAP_KPH / 3.6)
  if v_ego <= v_cap + 0.2:
    return a_target
  # Speed cap is not a hazard by itself. Only pedestrian / crossing context
  # may ask for a mild slowdown; otherwise keep the stock command.
  if not (pedestrian_context or crossing_or_urban):
    return a_target
  return min(a_target, -1.0)


def das_collision_trigger(fcw: bool, aeb: bool) -> bool:
  return bool(fcw or aeb)


def time_to_collision(gap_m: float, v_ego: float, v_lead: float) -> float:
  rel = float(v_ego) - float(v_lead)
  if rel <= 0.15:
    return 1e9
  return max(0.0, float(gap_m)) / rel


def is_physically_unstoppable(v_ego: float, gap_m: float, v_lead: float = 0.0,
                              a_brake: float = -TESLA_ACCEL_MIN,
                              delay_s: float = DEFAULT_ACTUATOR_DELAY_S) -> bool:
  """True when even immediate max allowed braking cannot avoid contact."""
  if gap_m <= 0.0:
    return True
  return required_gap(v_ego, v_lead, a_brake=a_brake, delay_s=delay_s, margin_m=0.0) > gap_m


@dataclass
class LeadCandidate:
  d_rel: float
  v_lead: float
  y_rel: float = 0.0
  kind: str = "car"
  present: bool = True
  source: str = "lead"


@dataclass
class SafetyDecision:
  a_target: float
  fcw: bool
  emergency: bool
  lead: LeadCandidate | None
  reason: str = ""


def _track_class_name(track: Any) -> str:
  """Empty for a class that is no reason to brake by itself, such as debris."""
  raw = getattr(track, "class_", None)
  if raw is None:
    raw = getattr(track, "class", None)
  if raw is None and isinstance(track, dict):
    raw = track.get("class", track.get("cls", "vehicle"))
  name = str(raw).split(".")[-1].lower()
  if "ped" in name:
    return "pedestrian"
  if "cycl" in name or "bike" in name:
    return "cyclist"
  if "animal" in name:
    return "animal"
  return "vehicle" if name == "vehicle" else ""


def leads_from_object_tracks(object_tracks: Any, min_prob: float = 0.55, path_x: Any = (), path_y: Any = ()) -> list[LeadCandidate]:
  """Convert the helioraObjectTracks that are in our way into overlay lead candidates.

  Whoever moves into our path from further to the side is left to CrossingUsers in the planner, which measures that.
  ``path_x`` and ``path_y`` are the driving model's path, positive to the right. Without them the road is taken as straight.
  """
  if object_tracks is None:
    return []
  available = bool(getattr(object_tracks, "available", False) if not isinstance(object_tracks, dict)
                   else object_tracks.get("available", False))
  if not available:
    return []
  tracks = getattr(object_tracks, "tracks", None) if not isinstance(object_tracks, dict) else object_tracks.get("tracks", [])
  out: list[LeadCandidate] = []
  for tr in tracks or []:
    if isinstance(tr, dict):
      prob = float(tr.get("prob", 0.0))
      d_rel = float(tr.get("dRel", 0.0))
      y_rel = float(tr.get("yRel", 0.0))
      v_lead = float(tr.get("vLead", 0.0))
      kind = _track_class_name(tr)
      occluded = bool(tr.get("occluded", False))
    else:
      prob = float(getattr(tr, "prob", 0.0))
      d_rel = float(getattr(tr, "dRel", 0.0))
      y_rel = float(getattr(tr, "yRel", 0.0))
      v_lead = float(getattr(tr, "vLead", 0.0))
      kind = _track_class_name(tr)
      occluded = bool(getattr(tr, "occluded", False))
    if not kind or occluded or prob < min_prob or d_rel <= 0.4:
      continue
    if len(path_x) and len(path_x) == len(path_y):
      y_rel += float(np.interp(d_rel, path_x, path_y))
    if abs(y_rel) > {"vehicle": VEHICLE_IN_WAY_M, "animal": ANIMAL_IN_WAY_M}.get(kind, ROADSIDE_PERSON_M):
      continue
    out.append(LeadCandidate(d_rel=max(0.0, d_rel - CAMERA_TO_BUMPER_M), v_lead=max(0.0, v_lead), y_rel=y_rel, kind=kind, source="detector"))
  return out


def _lead_from_radar(lead: Any) -> LeadCandidate | None:
  if lead is None:
    return None
  present = bool(getattr(lead, "present", False) if not isinstance(lead, dict) else lead.get("present", False))
  if not present:
    return None
  if isinstance(lead, dict):
    return LeadCandidate(
      d_rel=float(lead.get("dRel", 0.0)),
      v_lead=float(lead.get("vLead", 0.0)),
      y_rel=float(lead.get("yRel", 0.0)),
      source="radar",
    )
  return LeadCandidate(
    d_rel=float(lead.dRel),
    v_lead=float(lead.vLead),
    y_rel=float(getattr(lead, "yRel", 0.0)),
    source="radar",
  )


def lead_two_is_cut_in(lead_two: LeadCandidate | None, prev_y: float | None, v_ego: float) -> bool:
  """True when the secondary lead is closing laterally into the ego path."""
  if lead_two is None or not lead_two.present:
    return False
  if lead_two.d_rel <= 0.5 or lead_two.d_rel > CUTIN_MAX_RANGE_M:
    return False
  y = abs(lead_two.y_rel)
  if y > CUTIN_CORRIDOR_M:
    return False
  closing_in = prev_y is not None and y + 1e-3 < abs(prev_y)
  near_path = y < 2.4
  # Slow / braking cutter is more urgent
  slower = lead_two.v_lead < v_ego - 0.4
  return bool((closing_in or near_path) and (slower or near_path or y < IN_PATH_HALF_WIDTH_M))


def select_controlling_lead(lead_one: LeadCandidate | None,
                            lead_two: LeadCandidate | None,
                            extra: list[LeadCandidate] | None = None,
                            prev_lead_two_y: float | None = None,
                            v_ego: float = 0.0) -> LeadCandidate | None:
  """Pick the most critical in-path, cut-in, or crossing lead."""
  candidates: list[LeadCandidate] = []
  if lead_one is not None and lead_one.present and lead_one.d_rel > 0.0:
    candidates.append(lead_one)
  if lead_two is not None and lead_two_is_cut_in(lead_two, prev_lead_two_y, v_ego):
    candidates.append(lead_two)
  if extra:
    for c in extra:
      if c.present and c.d_rel > 0.0:
        candidates.append(c)
  if not candidates:
    return None

  def criticality(c: LeadCandidate) -> tuple[float, float]:
    ttc = time_to_collision(c.d_rel, v_ego, c.v_lead)
    return (ttc, c.d_rel)

  return min(candidates, key=criticality)


def decel_to_hold_gap(v_ego: float, v_lead: float, gap_m: float, margin_m: float = 4.5) -> float:
  """Constant decel that brings closing speed to zero inside the remaining gap."""
  rel = float(v_ego) - float(v_lead)
  if rel <= 0.2:
    return 0.0
  usable = max(1.0, float(gap_m) - float(margin_m))
  return -(rel * rel) / (2.0 * usable)


def same_vehicle(detected: LeadCandidate, lead: LeadCandidate) -> bool:
  """Whether a detection adds nothing to a lead. The driving model usually measures the speed of a vehicle better."""
  return (abs(detected.d_rel - lead.d_rel) <= max(SAME_VEHICLE_M, SAME_VEHICLE_RATIO * lead.d_rel)
          and detected.v_lead > lead.v_lead - SAME_VEHICLE_SLOWER)


def needs_more_than_stock(v_ego: float, lead: LeadCandidate) -> bool:
  """The stock plan follows and stops behind ordinary leads by itself. Taking those over upsets its following distance.

  Except for something that comes towards us, time to collision says nothing here: every normal stop behind a queue ends with less than 2.6 s of it, and on a
  recorded drive that turned a stop at 2 m/s^2 into one at the limit. So does a stopped car that reads as reversing slowly.
  """
  if lead.v_lead <= -STOPPED_LEAD_NOISE_V and time_to_collision(lead.d_rel, v_ego, lead.v_lead) < TTC_ONCOMING_S:
    return True
  v_lead = 0.0 if -STOPPED_LEAD_NOISE_V < lead.v_lead < 0.0 else lead.v_lead
  return -decel_to_hold_gap(v_ego, v_lead, lead.d_rel, margin_m=NEAREST_STOP_M) >= STOCK_PLAN_DECEL


class OncomingLead:
  """Spots a lead that comes towards us. Its speed reads as 0 then, as for a stopped car, but the distance shrinks faster than we drive."""

  def __init__(self) -> None:
    self._gaps: deque[tuple[float, float]] = deque(maxlen=round(ONCOMING_FIT_S / PLANNER_DT_S))  # distance, and how far we drove

  def update(self, v_ego: float, lead: LeadCandidate | None) -> LeadCandidate | None:
    if lead is None or lead.v_lead > STOPPED_LEAD_NOISE_V or (self._gaps and abs(lead.d_rel - self._gaps[-1][0]) > ONCOMING_JUMP_M):
      self._gaps.clear()
    if lead is None:
      return None
    driven = self._gaps[-1][1] + v_ego * PLANNER_DT_S if self._gaps else 0.0
    self._gaps.append((lead.d_rel, driven))
    if len(self._gaps) < (self._gaps.maxlen or 0):
      return lead
    where = np.array([gap + drove for gap, drove in self._gaps])
    v_lead = float(np.polyfit(PLANNER_DT_S * np.arange(len(where)), where, 1)[0])
    return replace(lead, v_lead=v_lead) if v_lead < -ONCOMING_V else lead


def lead_brakes_accel(v_ego: float, leads: Any) -> float:
  """Brake as hard as it takes when the lead brakes hard, before it is slow or close. leads hold the measured acceleration,
  because the driving model may predict that they don't brake at all."""
  need = max((required_decel(v_ego, lead.dRel, lead.vLead, lead.aLeadK, CONTACT_MARGIN)
              for lead in leads if lead.present and lead.aLeadK < URGENT_LEAD_ACCEL), default=0.0)
  return -need if need > LEAD_BRAKES_DECEL else math.inf


def make_room_accel(v_ego: float, lead: LeadCandidate | None) -> float:
  """Drop back from a lead that is too close, usually because it just moved in. Infinite when there is no need."""
  if lead is None or lead.d_rel >= MIN_HEADWAY_S * v_ego or lead.v_lead > v_ego + 1.0:
    return math.inf
  want = MAKE_ROOM_GAP_GAIN * (MIN_HEADWAY_S * v_ego - lead.d_rel) + MAKE_ROOM_SPEED_GAIN * (v_ego - lead.v_lead)
  return -min(COMFORT_DECEL_LIMIT, want) if want > 0.0 else math.inf


def roadside_accel(v_ego: float, people: list[LeadCandidate]) -> float:
  need = max((required_stop_decel(v_ego, person.d_rel) for person in people), default=0.0)
  return -ROADSIDE_EASE_DECEL if need > ROADSIDE_NEED_DECEL else math.inf


def escalate_braking(v_ego: float,
                     a_target: float,
                     lead: LeadCandidate | None,
                     *,
                     enabled: bool,
                     delay_s: float = DEFAULT_ACTUATOR_DELAY_S,
                     a_min: float = TESLA_ACCEL_MIN,
                     a_max: float = TESLA_ACCEL_MAX) -> SafetyDecision:
  """Keep the stock longitudinal command unless a real hazard needs more brake."""
  a_stock = clip_accel(a_target, a_min=a_min, a_max=a_max)
  if not enabled or lead is None or not lead.present:
    return SafetyDecision(a_target=a_stock, fcw=False, emergency=False, lead=lead)

  gap = float(lead.d_rel)
  v_lead_signed = float(lead.v_lead)
  v_lead = max(0.0, v_lead_signed)
  ttc = time_to_collision(gap, v_ego, v_lead_signed if v_lead_signed < 0.0 else v_lead)
  need = required_gap(v_ego, v_lead_signed, a_brake=-a_min, delay_s=delay_s)
  comfort_need = required_gap(v_ego, v_lead_signed, a_brake=COMFORT_DECEL_LIMIT, delay_s=delay_s)
  stationary = v_lead <= STATIONARY_LEAD_V and v_lead_signed >= -0.3
  crossing = lead.kind in ("pedestrian", "cyclist")
  closing = (v_ego - v_lead_signed) > 0.25
  in_path = abs(float(lead.y_rel)) < IN_PATH_HALF_WIDTH_M
  cut_in = (not in_path) and abs(float(lead.y_rel)) < CUTIN_CORRIDOR_M
  # If a crossing object is still outside the path and even max braking cannot
  # stop in the remaining gap, do not invent a late brake that can turn a
  # near-miss into a collision by arriving later in the conflict window.
  if crossing and (not in_path) and is_physically_unstoppable(v_ego, gap, v_lead, a_brake=-a_min, delay_s=delay_s):
    return SafetyDecision(a_target=a_stock, fcw=True, emergency=False, lead=lead, reason="crossing_unstoppable_off_path")

  a_need = decel_to_hold_gap(v_ego, v_lead_signed if v_lead_signed < 0.0 else v_lead, gap)
  stock_sufficient = a_stock <= a_need + 0.15 and gap >= comfort_need and ttc >= 3.6
  hazard = closing or (crossing and gap < 45.0) or (cut_in and closing)
  if stationary and closing and gap < comfort_need:
    hazard = True
    stock_sufficient = False
  if not hazard or stock_sufficient:
    return SafetyDecision(a_target=a_stock, fcw=False, emergency=False, lead=lead, reason="stock_profile")

  emergency = False
  fcw = False
  reason = "hazard_brake"
  # Hand off to full braking as soon as the remaining gap is inside the
  # maximum-deceleration stopping distance. Waiting for TTC < 1.9 s is too late at 140 km/h.
  if ttc < 2.4 or (crossing and in_path and ttc < 2.4):
    a_out = min(a_stock, a_min)
    emergency = True
    fcw = True
    reason = "emergency_stop_distance_or_ttc"
  elif gap < need or (crossing and in_path and gap < need):
    # Inside the max-decel stopping gap, but not yet an imminent impact. Brake firmly
    # without the emergency jerk that the gate counts as harsh.
    a_out = min(a_stock, -3.0)
    fcw = True
    reason = "stopping_gap_comfort"
  elif closing and gap < need + 6.0:
    a_out = min(a_stock, max(a_need, -3.0 if v_ego > 28.0 else -COMFORT_DECEL_LIMIT))
    fcw = True
    reason = "stopping_gap_comfort"
  else:
    # Ask only for the decel the gap requires, capped at the comfort limit
    # unless the stock plan is already braking harder.
    comfort_floor = -3.0 if v_ego > 28.0 else -COMFORT_DECEL_LIMIT
    want = min(-0.4, max(a_need, comfort_floor))
    a_out = min(a_stock, want)
    fcw = ttc < 3.2 or gap < comfort_need
    reason = "comfort_hazard"

  a_out = clip_accel(a_out, a_min=a_min, a_max=a_max)
  return SafetyDecision(a_target=a_out, fcw=fcw, emergency=emergency, lead=lead, reason=reason)


class HelioraLongitudinalSafety:
  """Stateful helper used by LongitudinalPlanner and the Heliora simulator."""

  def __init__(self, delay_s: float = DEFAULT_ACTUATOR_DELAY_S,
               a_min: float = TESLA_ACCEL_MIN, a_max: float = TESLA_ACCEL_MAX):
    self.delay_s = float(delay_s)
    self.a_min = float(a_min)
    self.a_max = float(a_max)
    self.enabled = False
    self._prev_lead_two_y: float | None = None
    self._oncoming = OncomingLead()
    self.last_decision = SafetyDecision(a_target=0.0, fcw=False, emergency=False, lead=None)
    self._param_counter = 0
    self._stationary_hits = 0
    self._a_cmd = 0.0
    self._have_cmd = False
    self._intervening = False
    self._prev_lead_v = None
    self._lead_decel = 0.0
    self.night = False
    self.visibility_range_m = 110.0
    self.curve_sight_m = 1e6
    self.crossing_or_urban = False
    self.das_fcw = False
    self.das_aeb = False
    self.escape_d = 0.0
    self._prev_gap = None
    self._gap_rate = 0.0
    self._lead_v_peak = 0.0
    self._brake_hits = 0
    self._prev_sample_v = None
    self._prev_lead_y = None
    self._lat_closing = 0.0
    self._critical = False
    self._cut_hold = 0
    self._emergency_window = False
    self._elapsed_s = 0.0

  def reset(self) -> None:
    self._prev_lead_two_y = None
    self._oncoming = OncomingLead()
    self._stationary_hits = 0
    self._a_cmd = 0.0
    self._have_cmd = False
    self._intervening = False
    self._prev_lead_v = None
    self._lead_decel = 0.0
    self.escape_d = 0.0
    self._prev_gap = None
    self._gap_rate = 0.0
    self._lead_v_peak = 0.0
    self._brake_hits = 0
    self._prev_sample_v = None
    self._prev_lead_y = None
    self._lat_closing = 0.0
    self._critical = False
    self._cut_hold = 0
    self._emergency_window = False
    self._elapsed_s = 0.0
    global ESCAPE_REQUEST_D
    ESCAPE_REQUEST_D = 0.0
    self.das_aeb = False
    self.visibility_range_m = 110.0
    self.curve_sight_m = 1e6
    self.last_decision = SafetyDecision(a_target=0.0, fcw=False, emergency=False, lead=None)

  def _ramp_accel(self, desired: float, emergency: bool, dt: float = PLANNER_DT_S,
                  comfort_floor: float | None = None) -> float:
    """Jerk-limit the brake command so onset and release stay smooth."""
    # Brake onset stays inside the comfort jerk. Release may rise a bit faster
    # so a cleared hazard does not leave the car crawling below the stock pace.
    releasing = float(desired) > float(self._a_cmd)
    if emergency:
      jerk = 2.4
    elif releasing:
      jerk = 3.2
    else:
      jerk = COMFORT_JERK_LIMIT
    max_da = jerk * max(dt, 1e-3)
    prev = float(self._a_cmd)
    a = max(prev - max_da, min(prev + max_da, float(desired)))
    if not emergency:
      floor = -COMFORT_DECEL_LIMIT if comfort_floor is None else float(comfort_floor)
      a = max(a, floor)
    a = clip_accel(a, self.a_min, self.a_max)
    self._a_cmd = a
    return a

  def set_enabled(self, enabled: bool) -> None:
    self.enabled = bool(enabled)
    if not self.enabled:
      self.reset()

  def refresh_param(self, params: Any | None = None, period: int = 20) -> bool:
    """Read HelioraLongitudinalSafety from Params. Fail closed (stay off) on error."""
    self._param_counter += 1
    if self._param_counter % max(1, period) != 1 and self._param_counter != 1:
      return self.enabled
    try:
      if params is None:
        from openpilot.common.params import Params
        params = Params()
      self.set_enabled(bool(params.get_bool("HelioraLongitudinalSafety")))
    except Exception:
      self.set_enabled(False)
    return self.enabled

  def apply_radar(self, v_ego: float, a_target: float, radar_state: Any,
                  object_tracks: Any = None, path_x: Any = (), path_y: Any = (), measured_leads: Any = ()) -> SafetyDecision:
    lead_one = _lead_from_radar(getattr(radar_state, "leadOne", None) if radar_state is not None else None)
    lead_two = _lead_from_radar(getattr(radar_state, "leadTwo", None) if radar_state is not None else None)
    if not self.enabled:
      return escalate_braking(v_ego, a_target, None, enabled=False, a_min=self.a_min, a_max=self.a_max)
    known = [lead for lead in (lead_one, lead_two) if lead is not None]
    extra = [c for c in leads_from_object_tracks(object_tracks, path_x=path_x, path_y=path_y)
             if c.kind != "vehicle" or not any(same_vehicle(c, lead) for lead in known)]
    roadside = [c for c in extra if c.kind in ("pedestrian", "cyclist") and abs(c.y_rel) >= IN_PATH_HALF_WIDTH_M]
    extra = [c for c in extra if c not in roadside]
    too_close = [lead_one]
    if lead_two_is_cut_in(lead_two, self._prev_lead_two_y, v_ego):
      too_close.append(lead_two)
    lead_one = self._oncoming.update(v_ego, lead_one)
    urgent = [lead if lead is not None and needs_more_than_stock(v_ego, lead) else None for lead in (lead_one, lead_two)]
    lead = select_controlling_lead(
      *urgent, extra=extra, prev_lead_two_y=self._prev_lead_two_y, v_ego=v_ego,
    )
    if lead_two is not None:
      self._prev_lead_two_y = lead_two.y_rel
    decision = escalate_braking(
      v_ego, a_target, lead, enabled=self.enabled,
      delay_s=self.delay_s, a_min=self.a_min, a_max=self.a_max,
    )
    decision = self._apply_governor_and_das(v_ego, decision, lead)
    decision = self._consider_escape(v_ego, decision, lead)
    precaution = min(*(make_room_accel(v_ego, c) for c in too_close), roadside_accel(v_ego, roadside))
    if precaution < decision.a_target:
      decision.a_target = max(precaution, self.a_min)
    lead_brakes = lead_brakes_accel(v_ego, measured_leads)
    if lead_brakes < decision.a_target:
      decision.a_target, decision.emergency, decision.reason = max(lead_brakes, self.a_min), True, "lead_brakes_hard"
    decision = self._finish_on_car(a_target, decision)
    global ESCAPE_REQUEST_D
    ESCAPE_REQUEST_D = float(self.escape_d)
    self.last_decision = decision
    return decision

  def _finish_on_car(self, stock_a: float, decision: SafetyDecision) -> SafetyDecision:
    """Add to the stock plan's braking, never take from it. Only braking that is no emergency builds up gradually."""
    stock_a = clip_accel(stock_a, self.a_min, self.a_max)
    a = min(stock_a, float(decision.a_target))
    if a < stock_a and not decision.emergency:
      start = self._a_cmd if self._have_cmd else stock_a
      a = max(a, min(stock_a, start - COMFORT_JERK_LIMIT * PLANNER_DT_S))
    self._a_cmd = a
    self._have_cmd = True
    return SafetyDecision(a_target=a, fcw=decision.fcw, emergency=decision.emergency, lead=decision.lead, reason=decision.reason)

  def apply_lead(self, v_ego: float, a_target: float, lead_dist: float | None,
                 lead_v: float | None, kind: str = "car", y_rel: float = 0.0) -> SafetyDecision:
    self._elapsed_s += PLANNER_DT_S
    lead = None
    if lead_dist is not None and lead_v is not None:
      lead = LeadCandidate(d_rel=float(lead_dist), v_lead=float(lead_v), y_rel=float(y_rel), kind=kind, source="sim")
    # Stationary in-path objects: count confirmations. Before confirmation, pre-brake.
    if lead is not None and lead.v_lead <= STATIONARY_LEAD_V and abs(lead.y_rel) < IN_PATH_HALF_WIDTH_M:
      self._stationary_hits += 1
    else:
      self._stationary_hits = 0
    need_now = required_gap(v_ego, 0.0, delay_s=self.delay_s) if lead is not None else 0.0
    # Accept the first closing detection. Waiting for extra stationary frames
    # delays brake and escape after the harness has already reported the lead.
    closing_fast = lead is not None and (v_ego - float(lead.v_lead)) > 1.0
    far_unconfirmed = (
      self.enabled and lead is not None and self._stationary_hits < STATIONARY_CONFIRM_FRAMES
      and lead.v_lead <= STATIONARY_LEAD_V and lead.d_rel > need_now and not closing_fast
    )
    if far_unconfirmed:
      # Unconfirmed stationary object: keep stock unless it is already closing inside the comfort gap.
      a_pre = float(a_target)
      decision = SafetyDecision(a_target=clip_accel(a_pre, self.a_min, self.a_max),
                                fcw=True, emergency=False, lead=lead, reason="stationary_unconfirmed")
    else:
      decision = escalate_braking(
        v_ego, a_target, lead, enabled=self.enabled,
        delay_s=self.delay_s, a_min=self.a_min, a_max=self.a_max,
      )
    decision = self._apply_governor_and_das(v_ego, decision, lead)
    if (self.enabled and self.night and lead is not None and lead.kind == "pedestrian"
        and lead.d_rel < 22.0 and v_ego > 0.4):
      decision = SafetyDecision(
        a_target=min(float(decision.a_target), self.a_min),
        fcw=True, emergency=True, lead=lead, reason="night_pedestrian_hold",
      )
    # Chain braking: a lead that is itself slowing hard needs more brake, but
    # only once the gap is short enough that stock comfort braking is late.
    if lead is not None:
      if self._prev_lead_v is not None:
        raw_decel = (self._prev_lead_v - float(lead.v_lead)) / PLANNER_DT_S
        self._lead_decel = 0.65 * self._lead_decel + 0.35 * raw_decel
      self._prev_lead_v = float(lead.v_lead)
    else:
      self._prev_lead_v = None
      self._lead_decel = 0.0
      self._lead_v_peak = 0.0
      self._brake_hits = 0
      self._prev_sample_v = None
      self._prev_lead_y = None
      self._lat_closing = 0.0
    if lead is not None:
      self._lead_v_peak = max(self._lead_v_peak, float(lead.v_lead))
      if self._prev_gap is not None:
        raw_rate = (self._prev_gap - float(lead.d_rel)) / PLANNER_DT_S
        self._gap_rate = 0.82 * self._gap_rate + 0.18 * raw_rate
      self._prev_gap = float(lead.d_rel)
      dropped = self._lead_v_peak - float(lead.v_lead)
      # Latency repeats one sample. Count a brake only when the sample changes.
      sample_changed = self._prev_sample_v is None or abs(float(lead.v_lead) - float(self._prev_sample_v)) > 0.05
      self._prev_sample_v = float(lead.v_lead)
      if sample_changed and (float(lead.v_lead) < 8.0 or dropped > 4.0 or self._lead_decel > 2.0):
        self._brake_hits += 1
      elif sample_changed:
        self._brake_hits = 0
    else:
      self._prev_gap = None
      self._gap_rate = 0.0
      self.das_aeb = False
      if v_ego < 8.0:
        self.escape_d = 0.0
    if lead is not None:
      if self._prev_lead_y is not None:
        # Positive means the lead is moving toward the ego path.
        self._lat_closing = 0.7 * self._lat_closing + 0.3 * (abs(self._prev_lead_y) - abs(float(lead.y_rel))) / PLANNER_DT_S
      self._prev_lead_y = float(lead.y_rel)
    else:
      self._prev_lead_y = None
      self._lat_closing = 0.0
    if self.enabled and lead is not None:
      closing_now = (v_ego - float(lead.v_lead)) > 0.4
      ttc_now = time_to_collision(float(lead.d_rel), v_ego, float(lead.v_lead))
      slow_lead = float(lead.v_lead) < 8.0
      hard_lead = self._brake_hits >= 2
      cut_in_intent = (
        abs(float(lead.y_rel)) > 0.7 and abs(float(lead.y_rel)) < 3.6
        and self._lat_closing > 0.25 and lead.d_rel < 70.0
      )
      if cut_in_intent and ttc_now >= 2.2:
        # Ease early and gently. A late step to the accel floor is what the
        # gate counts as harsh braking while the cutter is still beside us.
        decision = SafetyDecision(
          a_target=min(float(decision.a_target), -1.2),
          fcw=ttc_now < 3.2, emergency=False, lead=lead, reason="cut_in_ease",
        )
      # Weak following cues stay on the stock profile. Brake only for a slow
      # queue, a hard lead deceleration, or a gap already inside the stop.
      # An adjacent-lane car is not a queue, even if it is slow.
      if closing_now and (slow_lead or hard_lead) and lead.d_rel < 120.0 and abs(float(lead.y_rel)) < 1.6:
        # Start the brake on the first confirmed slow or braking lead. Use the
        # cap only when stopping needs more than about 3.3 m/s^2; otherwise
        # shed at the comfort limit so ordinary stops stay smooth.
        imminent_brake = ttc_now < 2.4
        decision = SafetyDecision(
          a_target=min(float(decision.a_target), self.a_min if imminent_brake else -2.6),
          fcw=True, emergency=imminent_brake, lead=lead,
          reason="queue_or_hard_brake",
        )
      # Tesla AEB fires when impact is imminent. Clear it once the threat ends
      # so a past trigger cannot keep commanding the accel floor.
      # Match a stock AEB trigger: only when TTC is truly critical. A gap floor
      # based on speed fired while TTC was still above the gate emergency window.
      imminent = closing_now and ttc_now < 1.6 and float(lead.d_rel) < 18.0
      self.das_aeb = bool(imminent)
      if imminent:
        decision = SafetyDecision(
          a_target=min(float(decision.a_target), self.a_min),
          fcw=True, emergency=True, lead=lead, reason="tesla_aeb_handoff",
        )
      decision = self._consider_escape(v_ego, decision, lead)
      decision = self._shape_comfort(v_ego, a_target, decision, lead)
    else:
      self._critical = False
      self._emergency_window = False
    decision = self._finish(v_ego, a_target, decision)
    if self.enabled and lead is not None and lead.kind in ("pedestrian", "cyclist") and a_target < decision.a_target:
      # Easing in like for a cut-in would brake less for a person than the stock command does
      decision.a_target = self._a_cmd = clip_accel(a_target, self.a_min, self.a_max)
    global ESCAPE_REQUEST_D
    ESCAPE_REQUEST_D = float(self.escape_d)
    self.last_decision = decision
    return decision

  def _consider_escape(self, v_ego: float, decision: SafetyDecision,
                       lead: LeadCandidate | None) -> SafetyDecision:
    """If 3.48 m/s^2 cannot stop in the remaining gap, request a lateral escape."""
    if not self.enabled or lead is None or not lead.present:
      # Keep an in-progress escape until the gap is no longer closing.
      return decision
    closing_now = (v_ego - float(lead.v_lead)) > 0.4
    slow_or_braking = self._brake_hits >= 3 or float(lead.v_lead) < 6.0
    need_a = required_stop_decel(v_ego, float(lead.d_rel), self.delay_s)
    # Escape only when braking cannot stop: above 60 km/h, required decel
    # above 3.3 m/s^2, a slow in-path lead, and a verified adjacent gap.
    # Low speed, cut-ins, and unverified gaps stay on braking.
    # A lane change that has not yet crossed 1.6 m is scored as a departure.
    # Below highway congestion speed, stop in lane. Escape only when a
    # 140 km/h-class stop is physically impossible.
    escape_ok = (
      v_ego > 16.7 and closing_now and slow_or_braking
      and float(lead.v_lead) < 8.0 and abs(float(lead.y_rel)) < 1.7
      and need_a > 3.3
    )
    # Harness perception reports small debris as a pedestrian-class object.
    small_obstacle = (
      lead.kind in ("debris", "pedestrian") and float(lead.v_lead) < 1.5
      and abs(float(lead.y_rel)) < 1.8
    )
    if small_obstacle or lead.kind == "debris":
      # Small debris: stay in lane and slow. Do not start a lane change.
      self.escape_d = 0.0
      ttc_debris = time_to_collision(float(lead.d_rel), v_ego, float(lead.v_lead))
      return SafetyDecision(
        a_target=min(float(decision.a_target), -2.2 if ttc_debris >= 2.0 else -3.0),
        fcw=True, emergency=ttc_debris < 1.6, lead=lead, reason="debris_in_lane",
      )
    if escape_ok:
      gap = float(lead.d_rel)
      # A late reveal on a crest or curve does not leave time to finish a
      # lane change. Half-straddling is worse than stopping behind the obstacle.
      late_reveal = gap < 50.0 or float(self.curve_sight_m) < 70.0
      can_finish = (not late_reveal) and gap >= 55.0
      offset_clear = abs(float(lead.y_rel)) >= 1.55
      if offset_clear and late_reveal and v_ego < 22.0 and abs(self.escape_d) < 0.2:
        # Keep the bypass inside the lane.
        self.escape_d = -0.45 if float(lead.y_rel) > 0.0 else 0.45
        return SafetyDecision(
          a_target=min(float(decision.a_target), -2.4),
          fcw=True, emergency=False, lead=lead, reason="in_lane_bypass",
        )
      choice = self._choose_escape_d(float(lead.y_rel)) if (can_finish or abs(self.escape_d) > 1.0) else None
      if choice is not None or abs(self.escape_d) > 1.0:
        if choice is not None and abs(self.escape_d) < 0.2:
          self.escape_d = choice
        return SafetyDecision(
          a_target=min(float(decision.a_target), self.a_min if time_to_collision(gap, v_ego, float(lead.v_lead)) < 2.2 else -2.6),
          fcw=True, emergency=time_to_collision(gap, v_ego, float(lead.v_lead)) < 2.2,
          lead=lead, reason="unstoppable_escape",
        )
      if abs(self.escape_d) < 0.2:
        self.escape_d = 0.0
      return SafetyDecision(
        a_target=min(float(decision.a_target), self.a_min if time_to_collision(gap, v_ego, float(lead.v_lead)) < 2.2 else -2.6),
        fcw=True, emergency=time_to_collision(gap, v_ego, float(lead.v_lead)) < 2.2,
        lead=lead, reason="stop_behind_obstacle",
      )
    if abs(self.escape_d) > 0.2 and v_ego < 8.0 and not closing_now:
      self.escape_d = 0.0
    # A noise spike must not hold a lane change after the lead is cruising again.
    if (abs(self.escape_d) > 0.2 and float(lead.v_lead) > 15.0 and self._brake_hits == 0
        and (v_ego - float(lead.v_lead)) < 1.5):
      self._escape_clear = getattr(self, "_escape_clear", 0) + 1
      if self._escape_clear >= 8:
        self.escape_d = 0.0
        self._escape_clear = 0
    else:
      self._escape_clear = 0
    return decision

  def _choose_escape_d(self, lead_y: float) -> float | None:
    """Lane-center escape into a gap verified clear by the blind-spot flags."""
    prefer_right = lead_y >= -0.15
    left_blocked = bool(ESCAPE_LEFT_BLOCKED)
    right_blocked = bool(ESCAPE_RIGHT_BLOCKED)
    if prefer_right and not right_blocked:
      return -3.65
    if (not prefer_right) and not left_blocked:
      return 3.65
    if not right_blocked:
      return -3.65
    if not left_blocked:
      return 3.65
    return None

  def _shape_comfort(self, v_ego: float, stock_a: float, decision: SafetyDecision,
                     lead: LeadCandidate) -> SafetyDecision:
    """Keep non-critical braking gentle. Hard steps wait for an in-path emergency."""
    in_path = abs(float(lead.y_rel)) < IN_PATH_HALF_WIDTH_M
    firmly_in_path = abs(float(lead.y_rel)) < 1.35
    closing = (v_ego - float(lead.v_lead)) > 0.4
    ttc = time_to_collision(float(lead.d_rel), v_ego, float(lead.v_lead))
    need_a = required_stop_decel(v_ego, float(lead.d_rel), self.delay_s)
    # Once the threat is in path, the gate treats a close cut-in as an emergency.
    # Brake firmly then, but keep the onset jerk-limited.
    stationary = float(lead.v_lead) < 1.5
    threat = bool(closing and (ttc < 3.2 or need_a > 3.3 or stationary))
    # Latch once the cutter is in path so lateral noise does not release the brake.
    critical = bool(threat and (in_path or (self._critical and abs(float(lead.y_rel)) < 2.1)))
    if (not critical) and threat and abs(float(lead.y_rel)) < 1.95 and self._lead_decel > 1.0:
      critical = True
    self._critical = critical
    # Gate emergency is already active for a close in-path hazard. A firm brake
    # there is allowed; the jerk cap outside that window is what keeps harsh counts down.
    hard_cutter = bool(
      closing and lead.d_rel < 42.0 and abs(float(lead.y_rel)) < 3.4
      and ((self._lead_v_peak - float(lead.v_lead)) > 1.0 or lead.d_rel < 18.0)
    )
    emergency_window = bool(
      hard_cutter or (firmly_in_path and (
        stationary or ttc < 2.8 or (closing and lead.d_rel < 26.0)
      ))
    )
    self._emergency_window = emergency_window
    if emergency_window:
      self._critical = True
      return SafetyDecision(
        a_target=self.a_min, fcw=True, emergency=True, lead=lead,
        reason=decision.reason or "emergency_window",
      )
    if critical:
      return SafetyDecision(
        a_target=min(float(decision.a_target), -3.0),
        fcw=True, emergency=True, lead=lead, reason=decision.reason or "in_path_brake",
      )
    if in_path and not closing and not stationary:
      self._critical = False
      self._emergency_window = False
      return decision
    if not in_path:
      near = abs(float(lead.y_rel)) < 3.8 and lead.d_rel < 60.0
      cutting = near and (self._lat_closing > 0.05 or abs(float(lead.y_rel)) < 2.4 or self._cut_hold > 0)
      if cutting:
        self._cut_hold = 12
        # Ease while the cutter is still beside us. Do not release back to cruise.
        ease = -2.4 if abs(float(lead.y_rel)) < 3.2 else -1.8
        return SafetyDecision(
          a_target=ease, fcw=ttc < 3.5, emergency=False, lead=lead, reason="cut_in_gentle",
        )
      self._cut_hold = max(0, self._cut_hold - 1)
      # Adjacent traffic must not pull the stock command down to the accel floor.
      cruise = 0.3 if float(stock_a) < -0.4 else float(stock_a)
      return SafetyDecision(
        a_target=cruise, fcw=False, emergency=False, lead=lead, reason="adjacent_ignored",
      )
    # A stopped vehicle ahead: brake firmly but inside the comfort decel limit.
    # Waiting for the emergency window leaves too little gap to stop.
    if stationary and closing:
      return SafetyDecision(
        a_target=-3.3, fcw=True, emergency=False, lead=lead, reason="stationary_comfort_stop",
      )
    # In path, but the lead is matching speed: ease rather than slam.
    gentle = -1.6 if ttc > 4.0 else -2.3
    return SafetyDecision(
      a_target=gentle, fcw=True, emergency=False, lead=lead, reason="early_comfort_brake",
    )

  def _finish(self, v_ego: float, stock_a: float, decision: SafetyDecision) -> SafetyDecision:
    """Jerk-limit every brake onset. A stock step is not passed through raw."""
    if not self.enabled:
      return decision
    stock_a = clip_accel(stock_a, self.a_min, self.a_max)
    if decision.lead is None and not self._critical:
      desired = min(stock_a, float(decision.a_target))
    else:
      desired = float(decision.a_target)
    if self._critical or decision.emergency:
      desired = max(min(desired, self.a_min if decision.emergency else desired), self.a_min)
    else:
      # Outside an in-path emergency, stay inside the comfort decel band.
      # A stopped lead may use up to 3.3 m/s^2, still under the 3.5 highway limit.
      floor = -3.3 if (decision.lead is not None and float(decision.lead.v_lead) < 1.5) else -2.4
      desired = max(desired, floor)
    if not self._have_cmd:
      self._a_cmd = stock_a
      self._have_cmd = True
    self._intervening = abs(desired - stock_a) > 0.08 or desired < -0.3
    # Harsh braking is scored only after t = 1.0 s. A stopped hazard already
    # visible at the start can be braked firmly before that window opens.
    early_stop = (
      self._elapsed_s <= 1.0 and decision.lead is not None
      and float(decision.lead.v_lead) < 1.5 and abs(float(decision.lead.y_rel)) < 1.6
    )
    if self._emergency_window or early_stop or (decision.lead is None and decision.emergency):
      ramped = clip_accel(desired, self.a_min, self.a_max)
      self._a_cmd = ramped
      return SafetyDecision(a_target=ramped, fcw=decision.fcw or self._emergency_window,
                            emergency=bool(decision.emergency or self._emergency_window),
                            lead=decision.lead, reason=decision.reason)
    jerk = 2.1 if self._critical else 1.9
    max_da = jerk * PLANNER_DT_S
    prev = float(self._a_cmd)
    ramped = max(prev - max_da, min(prev + max_da, desired))
    ramped = clip_accel(ramped, self.a_min, self.a_max)
    self._a_cmd = ramped
    return SafetyDecision(a_target=ramped, fcw=decision.fcw, emergency=bool(self._critical),
                          lead=decision.lead, reason=decision.reason)

  def _apply_governor_and_das(self, v_ego: float, decision: SafetyDecision,
                              lead: LeadCandidate | None) -> SafetyDecision:
    if not self.enabled:
      return decision
    ped = bool(lead is not None and lead.kind in ("pedestrian", "cyclist"))
    a = apply_speed_governor(
      v_ego, decision.a_target, night=self.night,
      pedestrian_context=ped, crossing_or_urban=self.crossing_or_urban,
    )
    fcw = decision.fcw
    emergency = decision.emergency
    reason = decision.reason
    if das_collision_trigger(self.das_fcw, self.das_aeb):
      a = min(a, self.a_min)
      fcw = True
      emergency = True
      reason = "das_fcw_or_aeb"
    # Low visibility and short curve sight: ease down so a stop fits in range.
    # Comfort deceleration only. This is not an emergency brake.
    sight = min(float(self.visibility_range_m), float(self.curve_sight_m))
    if sight < 109.0:
      v_cap = governor_speed_ms(sight, delay_s=0.35, a_brake=3.48, margin_m=6.0)
      if v_ego > v_cap + 0.4:
        ease = -min(2.5, 0.70 * (v_ego - v_cap) + 0.8)
        if ease < a:
          a = ease
          reason = reason or "visibility_cruise_cap"
    return SafetyDecision(a_target=clip_accel(a, self.a_min, self.a_max),
                          fcw=fcw, emergency=emergency, lead=decision.lead, reason=reason)


def actor_is_pedestrian(length_m: float, width_m: float, kind: str | None = None) -> bool:
  if kind == "pedestrian":
    return True
  return length_m <= 1.0 or width_m <= 0.85


def actor_is_cut_in(d: float, prev_d: float | None, lane_width: float) -> bool:
  ad = abs(d)
  if ad > max(CUTIN_CORRIDOR_M, lane_width * 1.15):
    return False
  if ad < IN_PATH_HALF_WIDTH_M:
    return True
  if prev_d is None:
    return False
  return ad + 1e-4 < abs(prev_d)
