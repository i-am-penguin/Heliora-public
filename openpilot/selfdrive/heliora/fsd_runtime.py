"""Runtime glue: Params + SubMaster -> FSDPlanner. Safe to import from plannerd/modeld."""
from __future__ import annotations

import math

from openpilot.selfdrive.heliora.fsd_parity import (
  FSDInputs,
  FSDOutputs,
  FSDPlanner,
  KPH_TO_MS,
  TL_NONE,
  desire_to_nav,
)
from openpilot.selfdrive.heliora.offline_nav import UAEOfflineRouter
from openpilot.selfdrive.heliora.uae_osm import UAEMapIndex


def _pbool(params, key: str, default: bool = False) -> bool:
  try:
    return bool(params.get_bool(key))
  except Exception:
    return default


def _pint(params, key: str, default: int = 0) -> int:
  try:
    v = params.get(key, return_default=True)
    return int(v) if v is not None else default
  except Exception:
    return default


def _pfloat(params, key: str, default: float = 0.0) -> float:
  try:
    v = params.get(key, return_default=True)
    return float(v) if v is not None else default
  except Exception:
    return default


class FSDRuntime:
  def __init__(self, params=None):
    self.params = params
    self.planner = FSDPlanner()
    self.router = UAEOfflineRouter()
    self.map_index = UAEMapIndex.load()
    self._route = None
    self._dest = None
    self.last_outputs = FSDOutputs()
    self.enabled = False
    self.refresh_params()

  def refresh_params(self) -> None:
    p = self.params
    if p is None:
      self.enabled = False
      return
    master = _pbool(p, "HelioraFSD", False)
    self.enabled = master
    self.planner.enable_traffic = master and _pbool(p, "HelioraFSDTrafficControl", False)
    self.planner.enable_yield = master and _pbool(p, "HelioraFSDYield", False)
    self.planner.enable_auto_lc = master and _pbool(p, "HelioraFSDAutoLaneChange", False)
    self.planner.enable_nav = master and _pbool(p, "HelioraFSDNav", False)
    self.planner.enable_vru = master and _pbool(p, "HelioraFSDVRU", False)
    self.planner.enable_construction = master and _pbool(p, "HelioraFSDConstruction", False)
    self.planner.enable_weather = master and _pbool(p, "HelioraFSDWeather", False)
    self.planner.enable_mrm = master and _pbool(p, "HelioraFSDMRM", False)
    self.planner.enable_speed_profile = master and _pbool(p, "HelioraFSDSpeedProfileEnable", False)
    self.planner.enable_school = master and _pbool(p, "HelioraFSDSchool", False)
    self.planner.enable_merge = master and _pbool(p, "HelioraFSDMerge", False)
    self.planner.enable_narrow = master and _pbool(p, "HelioraFSDNarrow", False)
    self.planner.enable_pass_around = master and _pbool(p, "HelioraFSDPassAround", False)
    self.planner.enable_emergency = master and _pbool(p, "HelioraFSDEmergency", False)
    self.planner.enable_toll = master and _pbool(p, "HelioraFSDToll", False)
    self.planner.enable_hazards = master and _pbool(p, "HelioraFSDHazards", False)
    self.planner.profile = _pint(p, "HelioraFSDSpeedProfile", 1)
    self.planner.follow_override_s = _pfloat(p, "HelioraFSDFollowSeconds", 0.0)

  def _gps(self, sm) -> tuple[float, float] | None:
    for key in ("gpsLocation", "gpsLocationExternal"):
      try:
        if sm.alive[key]:
          g = sm[key]
          if abs(g.latitude) > 0.1:
            return float(g.latitude), float(g.longitude)
      except Exception:
        continue
    return None

  def _nav(self, sm, lat: float | None, lon: float | None) -> tuple[str, float, str]:
    desire, dist, mtype = "none", float("inf"), ""
    try:
      if sm.alive.get("navInstruction", False) or (hasattr(sm, "alive") and sm.alive["navInstruction"]):
        nav = sm["navInstruction"]
        mtype = str(nav.maneuverType or "")
        desire = desire_to_nav(mtype, str(nav.maneuverModifier or ""))
        dist = float(nav.maneuverDistance)
        if desire != "none":
          return desire, dist, mtype
    except Exception:
      pass
    if not self.planner.enable_nav or self.params is None or lat is None:
      return desire, dist, mtype
    try:
      dest = self.params.get("NavDestination")
    except Exception:
      dest = None
    if not dest:
      self._route = None
      return desire, dist, mtype
    key = (round(float(dest["latitude"]), 5), round(float(dest["longitude"]), 5))
    if self._route is None or self._dest != key:
      self._route = self.router.route(lat, lon, float(dest["latitude"]), float(dest["longitude"]))
      self._dest = key
    inst = self.router.instruction_at(self._route, lat, lon)
    if inst.get("valid"):
      return str(inst.get("desire", "none")), float(inst.get("maneuverDistance", float("inf"))), str(inst.get("maneuverType", ""))
    return desire, dist, mtype

  def build_inputs(self, sm) -> FSDInputs:
    cs = sm["carState"]
    inp = FSDInputs()
    inp.v_ego = float(cs.vEgo)
    inp.a_ego = float(getattr(cs, "aEgo", 0.0))
    inp.standstill = bool(cs.standstill)
    inp.gas_pressed = bool(cs.gasPressed)
    inp.brake_pressed = bool(cs.brakePressed)
    inp.left_blinker = bool(cs.leftBlinker)
    inp.right_blinker = bool(cs.rightBlinker)
    inp.left_blindspot = bool(cs.leftBlindspot)
    inp.right_blindspot = bool(cs.rightBlindspot)
    try:
      gear = str(cs.gearShifter)
      inp.in_park = "park" in gear.lower()
      inp.gear_drive = "drive" in gear.lower() or gear.lower() in ("drive", "d")
    except Exception:
      inp.gear_drive = True

    p = self.params
    if p is not None:
      inp.traffic_light = _pint(p, "HelioraDASTrafficLight", TL_NONE)
      sl = _pfloat(p, "HelioraDASStopLineM", 0.0)
      inp.stop_line_m = sl if sl > 0.0 else float("inf")
      inp.wipers_active = _pbool(p, "HelioraWipersActive", False)
      inp.posted_limit_kph = float(_pint(p, "HelioraUAEFusedLimitKph", 0) or _pint(p, "HelioraUAESpeedLimitKph", 0))
      inp.school_zone = _pbool(p, "HelioraUAESchoolZoneControl", False) and _pint(p, "HelioraUAEFusedLimitKph", 0) in (0, 30, 40)
      sign = ""
      try:
        raw = p.get("HelioraUAEActiveAdvisory", return_default=True)
        sign = (raw.decode() if isinstance(raw, (bytes, bytearray)) else str(raw or "")).lower()
      except Exception:
        sign = ""
      inp.stop_sign = "stop" in sign
      inp.give_way = "give way" in sign or "yield" in sign
      inp.school_bus = "school bus" in sign
      inp.fog = "fog" in sign
      inp.emergency_vehicle = "emergency" in sign
      inp.hazards_ahead = "hazard" in sign

    try:
      radar = sm["radarState"]
      lead = radar.leadOne
      inp.lead_present = bool(lead.present)
      if lead.present:
        inp.lead_d_rel = float(lead.dRel)
        inp.lead_v = float(lead.vLead)
        inp.lead_stationary = abs(float(lead.vLead)) < 0.8
        inp.slower_lead = float(lead.vLead) < inp.v_ego - 2.0
    except Exception:
      pass

    try:
      mv = sm["modelV2"]
      inp.model_should_stop = bool(mv.action.shouldStop)
      inp.model_desired_accel = float(mv.action.desiredAcceleration)
      if len(mv.roadEdges) >= 2 and len(mv.roadEdges[0].y) and len(mv.roadEdges[1].y):
        inp.left_road_edge_m = abs(float(mv.roadEdges[0].y[0]))
        inp.right_road_edge_m = abs(float(mv.roadEdges[1].y[0]))
      if len(mv.laneLines) >= 4 and len(mv.laneLineProbs) >= 4:
        inp.lane_to_left = float(mv.laneLineProbs[0]) > 0.5
        inp.lane_to_right = float(mv.laneLineProbs[3]) > 0.5
      # VRU proxy: e2e wants to stop with no vehicle lead
      if inp.model_should_stop and not inp.lead_present and inp.v_ego < 15.0:
        inp.pedestrian_in_path = True
    except Exception:
      pass

    try:
      inp.v_cruise = float(cs.vCruise) * KPH_TO_MS
    except Exception:
      pass

    try:
      dm = sm["driverMonitoringState"]
      inp.dm_no_response = bool(dm.noResponseForceDecel)
    except Exception:
      pass

    gps = self._gps(sm)
    lat = lon = None
    if gps is not None:
      lat, lon = gps
      ctx = self.map_index.query(lat, lon)
      inp.roundabout = bool(ctx.near_roundabout)
      inp.toll_gantry = bool(ctx.near_toll_gate)
      inp.no_lane_change_zone = bool(ctx.in_no_lane_change_zone)
      if ctx.in_school_zone:
        inp.school_zone = True
      if ctx.near_roundabout:
        # left-priority occupancy proxy: left BSM or left road-edge vehicle not available;
        # treat left blinker-side lead as circulating traffic when a lead is close
        inp.roundabout_left_occupied = bool(inp.left_blindspot or (inp.lead_present and inp.lead_d_rel < 18.0))

    desire, dist, mtype = self._nav(sm, lat, lon)
    inp.nav_desire = desire
    inp.nav_maneuver_m = dist
    inp.nav_maneuver_type = mtype
    inp.unprotected_turn = desire in ("turnLeft", "turnRight") and dist < 50.0
    inp.u_turn = "uturn" in (mtype or "").lower()
    inp.merge = mtype in ("merge", "fork", "on ramp") or "merge" in (mtype or "")
    return inp

  def update(self, sm) -> FSDOutputs:
    self.refresh_params()
    if not self.enabled:
      self.last_outputs = FSDOutputs()
      return self.last_outputs
    self.last_outputs = self.planner.update(self.build_inputs(sm))
    if self.params is not None:
      try:
        if self.last_outputs.advisory:
          self.params.put("HelioraFSDAdvisory", self.last_outputs.advisory)
        if self.last_outputs.green_chime:
          self.params.put_bool("HelioraFSDGreenChimeNow", True)
        self.params.put("HelioraFSDDesire", self.last_outputs.desire)
        self.params.put("HelioraFSDAutoLaneChangeDir", self.last_outputs.auto_lane_change)
      except Exception:
        pass
    return self.last_outputs


def apply_longitudinal(a_stock: float, should_stop_stock: bool, out: FSDOutputs) -> tuple[float, bool]:
  """Take the more conservative of stock planner and FSD overlay."""
  a = a_stock
  stop = should_stop_stock
  if out.a_target < a:
    a = out.a_target
  if out.should_stop:
    stop = True
  if math.isfinite(out.v_cap_ms) and out.a_target < 0.0:
    a = min(a, out.a_target)
  return float(a), bool(stop)
