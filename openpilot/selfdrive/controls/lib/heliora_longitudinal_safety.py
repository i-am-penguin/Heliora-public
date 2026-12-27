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
from dataclasses import dataclass
from typing import Any

# Tesla Model Y opendbc CarControllerParams / panda TESLA_LONG_LIMITS
TESLA_ACCEL_MIN = -3.48
TESLA_ACCEL_MAX = 2.0
# Global openpilot planner clip (opendbc.car.interfaces)
OP_ACCEL_MIN = -3.5
OP_ACCEL_MAX = 2.0

DEFAULT_ACTUATOR_DELAY_S = 0.15
PLANNER_PERIOD_S = 0.05
STOP_MARGIN_M = 3.5
COMFORT_BRAKE = 2.5
EARLY_BRAKE = 2.8
TTC_EMERGENCY_S = 2.6
TTC_EARLY_S = 4.0
CUTIN_MAX_RANGE_M = 85.0
PED_MAX_RANGE_M = 95.0
IN_PATH_HALF_WIDTH_M = 1.6
PED_CORRIDOR_M = 4.2
CUTIN_CORRIDOR_M = 4.1
STATIONARY_LEAD_V = 0.8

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


def required_gap(v_ego: float, v_lead: float, a_brake: float = -TESLA_ACCEL_MIN,
                 delay_s: float = DEFAULT_ACTUATOR_DELAY_S,
                 margin_m: float = STOP_MARGIN_M) -> float:
  """Gap needed so ego can match a slower lead without using more than a_brake."""
  ego_stop = stopping_distance(v_ego, a_brake=a_brake, delay_s=delay_s)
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
  # Gentle pre-brake toward the cap; full brake is reserved for a confirmed lead.
  return min(a_target, -1.2 if v_ego < v_cap + 3.0 else -2.0)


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
  return "vehicle"


def leads_from_object_tracks(object_tracks: Any, min_prob: float = 0.55) -> list[LeadCandidate]:
  """Convert helioraObjectTracks into overlay lead candidates.

  Pedestrians and cyclists are only available from this detector path.
  Vehicles from the detector can supplement model/radar leads for cut-ins.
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
    if occluded or prob < min_prob or d_rel <= 0.4:
      continue
    # Crossing / near-path objects only. Adjacent-lane vehicles stay with leadTwo.
    corridor = 4.2 if kind in ("pedestrian", "cyclist") else 3.6
    if abs(y_rel) > corridor:
      continue
    out.append(LeadCandidate(d_rel=d_rel, v_lead=max(0.0, v_lead), y_rel=y_rel, kind=kind, source="detector"))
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


def escalate_braking(v_ego: float,
                     a_target: float,
                     lead: LeadCandidate | None,
                     *,
                     enabled: bool,
                     delay_s: float = DEFAULT_ACTUATOR_DELAY_S,
                     a_min: float = TESLA_ACCEL_MIN,
                     a_max: float = TESLA_ACCEL_MAX) -> SafetyDecision:
  """Apply earlier / stronger braking when the Param is enabled."""
  a_out = clip_accel(a_target, a_min=a_min, a_max=a_max)
  if not enabled or lead is None or not lead.present:
    return SafetyDecision(a_target=a_out, fcw=False, emergency=False, lead=lead)

  gap = float(lead.d_rel)
  v_lead = max(0.0, float(lead.v_lead))
  ttc = time_to_collision(gap, v_ego, v_lead)
  need = required_gap(v_ego, v_lead, a_brake=-a_min, delay_s=delay_s)
  stationary = v_lead <= STATIONARY_LEAD_V
  crossing = lead.kind in ("pedestrian", "cyclist")
  closing = (v_ego - v_lead) > 0.25
  in_path = abs(float(lead.y_rel)) < IN_PATH_HALF_WIDTH_M
  # If a crossing object is still outside the path and even max braking cannot
  # stop in the remaining gap, do not invent a late brake that can turn a
  # near-miss into a collision by arriving later in the conflict window.
  if crossing and (not in_path) and is_physically_unstoppable(v_ego, gap, v_lead, a_brake=-a_min, delay_s=delay_s):
    return SafetyDecision(a_target=a_out, fcw=True, emergency=False, lead=lead, reason="crossing_unstoppable_off_path")

  emergency = False
  fcw = False
  reason = ""

  if gap < need or ttc < TTC_EMERGENCY_S or (stationary and gap < need + 8.0) or (crossing and (gap < need or ttc < 3.2)):
    a_out = min(a_out, a_min)
    emergency = True
    fcw = True
    reason = "emergency_stop_distance_or_ttc"
  elif closing and (gap < need + 14.0 or ttc < TTC_EARLY_S or crossing or stationary):
    a_out = min(a_out, -EARLY_BRAKE)
    fcw = ttc < 3.4 or gap < need + 6.0
    reason = "early_brake"
  elif closing and gap < need + 22.0:
    a_out = min(a_out, -COMFORT_BRAKE)
    reason = "comfort_close"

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
    self.last_decision = SafetyDecision(a_target=0.0, fcw=False, emergency=False, lead=None)
    self._param_counter = 0
    self._stationary_hits = 0
    self.night = False
    self.crossing_or_urban = False
    self.das_fcw = False
    self.das_aeb = False

  def reset(self) -> None:
    self._prev_lead_two_y = None
    self._stationary_hits = 0
    self.last_decision = SafetyDecision(a_target=0.0, fcw=False, emergency=False, lead=None)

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
                  object_tracks: Any = None) -> SafetyDecision:
    lead_one = _lead_from_radar(getattr(radar_state, "leadOne", None) if radar_state is not None else None)
    lead_two = _lead_from_radar(getattr(radar_state, "leadTwo", None) if radar_state is not None else None)
    extra = leads_from_object_tracks(object_tracks)
    lead = select_controlling_lead(
      lead_one, lead_two, extra=extra, prev_lead_two_y=self._prev_lead_two_y, v_ego=v_ego,
    )
    if lead_two is not None:
      self._prev_lead_two_y = lead_two.y_rel
    decision = escalate_braking(
      v_ego, a_target, lead, enabled=self.enabled,
      delay_s=self.delay_s, a_min=self.a_min, a_max=self.a_max,
    )
    decision = self._apply_governor_and_das(v_ego, decision, lead)
    self.last_decision = decision
    return decision

  def apply_lead(self, v_ego: float, a_target: float, lead_dist: float | None,
                 lead_v: float | None, kind: str = "car", y_rel: float = 0.0) -> SafetyDecision:
    lead = None
    if lead_dist is not None and lead_v is not None:
      lead = LeadCandidate(d_rel=float(lead_dist), v_lead=float(lead_v), y_rel=float(y_rel), kind=kind, source="sim")
    # Stationary in-path objects: count confirmations. Before confirmation, pre-brake.
    if lead is not None and lead.v_lead <= STATIONARY_LEAD_V and abs(lead.y_rel) < IN_PATH_HALF_WIDTH_M:
      self._stationary_hits += 1
    else:
      self._stationary_hits = 0
    need_now = required_gap(v_ego, 0.0, delay_s=self.delay_s) if lead is not None else 0.0
    far_unconfirmed = (
      self.enabled and lead is not None and self._stationary_hits < STATIONARY_CONFIRM_FRAMES
      and lead.v_lead <= STATIONARY_LEAD_V and lead.d_rel > need_now
    )
    if far_unconfirmed:
      a_pre = min(float(a_target), -1.0)
      decision = SafetyDecision(a_target=clip_accel(a_pre, self.a_min, self.a_max),
                                fcw=True, emergency=False, lead=lead, reason="stationary_prebrake")
    else:
      decision = escalate_braking(
        v_ego, a_target, lead, enabled=self.enabled,
        delay_s=self.delay_s, a_min=self.a_min, a_max=self.a_max,
      )
    decision = self._apply_governor_and_das(v_ego, decision, lead)
    if (self.enabled and self.night and lead is not None and lead.kind == "pedestrian"
        and lead.d_rel < 22.0 and v_ego > 0.4):
      decision = SafetyDecision(
        a_target=self.a_min, fcw=True, emergency=True, lead=lead, reason="night_pedestrian_hold",
      )
    self.last_decision = decision
    return decision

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
