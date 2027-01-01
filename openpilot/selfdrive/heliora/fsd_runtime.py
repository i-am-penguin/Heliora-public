"""Runtime glue: Params + SubMaster -> FSDPlanner. Safe to import from plannerd/modeld."""
from __future__ import annotations

import datetime as dt
import math
import threading
import time

from openpilot.common.swaglog import cloudlog
from openpilot.selfdrive.heliora.fsd_parity import (
  FSDInputs,
  FSDOutputs,
  FSDPlanner,
  KPH_TO_MS,
  PLANNER_DT_S,
  STOCK_HANDLED,
  TL_NONE,
  TL_RED,
  desire_to_nav,
)
from openpilot.selfdrive.heliora.gap_choice import BLIND_SPOT_UNAVAILABLE, TESLA_LANE, FrontTracker, LaneEnd, front_car, lane_end_m
from openpilot.selfdrive.heliora.mapfusion.fusion import MapFusionEngine, advance
from openpilot.selfdrive.heliora.mapfusion.providers import (
  GoogleProvider,
  HereProvider,
  OsmProvider,
  TeslaFleetNavProvider,
  TeslaNavProvider,
  TomTomProvider,
  WazeProvider,
  parse_waze_deeplink,
)
from openpilot.selfdrive.heliora.nav_lane_change import Lane, adjacent_lane_ok
from openpilot.selfdrive.heliora.offline_nav import shared_router
from openpilot.selfdrive.heliora.stop_evidence import StopLineFreeze
from openpilot.selfdrive.heliora.sunnypilot.green_light import GreenLightAlert
from openpilot.selfdrive.heliora.uae_osm import UAEMapIndex
from openpilot.selfdrive.heliora.uae_roundabout import RoundaboutMonitor, actors_from_tracks
from openpilot.selfdrive.heliora.uae_rules import UAE_TZ, active_school_limit_kph, resolve_emirate
from openpilot.selfdrive.heliora.visibility import View


UNPROTECTED_TYPES = ("turn", "end of road", "uturn", "roundabout", "rotary")
MERGE_ZONE_M = 400.0
SIDE_MAX_AGE_S = 0.5  # modeld sends helioraMultiCamState at 20 Hz
TRACKS_MAX_AGE_S = 0.5
SIREN_MAX_AGE_S = 2.0
VIEW_MAX_AGE_S = 2.0


def _pbool(params, key: str, default: bool = False) -> bool:
  try:
    # get_bool ignores keys.h defaults; get(..., return_default=True) honors them.
    v = params.get(key, return_default=True)
    if v is None:
      return default
    return bool(v)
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


def _pstr(params, key: str) -> str:
  try:
    v = params.get(key, return_default=True)
    return v.decode() if isinstance(v, (bytes, bytearray)) else str(v or "")
  except Exception:
    return ""


def _age_s(sm, service: str) -> float:
  return (sm.logMonoTime["modelV2"] - sm.logMonoTime[service]) * 1e-9


class FSDRuntime:
  def __init__(self, params=None):
    self.params = params
    self.planner = FSDPlanner()
    self._engaged = False
    self.router = shared_router()
    self.map_index = UAEMapIndex.load()
    self.roundabout = RoundaboutMonitor()
    self._route = None
    self._route_thread: threading.Thread | None = None
    self._dest = None
    self._nav_modifier = ""
    self._nav_lanes: tuple[Lane, ...] = ()
    self._last_advisory: str | None = None
    self.last_outputs = FSDOutputs()
    self.notice = ""  # from the planner, shown before our own advisory
    self._route_turn = ""
    self.enabled = False
    self.map_fusion_enabled = False
    self._das_freeze = StopLineFreeze()
    self._lane_end = LaneEnd()
    self._fronts = FrontTracker(), FrontTracker()
    self._green_light = GreenLightAlert()
    self._fusion = None
    self._fleet = None
    self.road_obstacles = None  # set by the planner
    self._fused = None
    self._fusion_t = 0.0
    self._fusion_busy = False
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
    self.map_fusion_enabled = master and _pbool(p, "HelioraMapFusion", False)
    if self.map_fusion_enabled and self._fusion is None:
      self._fleet = TeslaFleetNavProvider(p, router=self.router)
      self._fusion = MapFusionEngine([
        TeslaNavProvider(p),
        self._fleet,
        OsmProvider(router=self.router),
        GoogleProvider(p),
        WazeProvider(p),
        HereProvider(p),
        TomTomProvider(p),
      ])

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
    self._nav_modifier, self._nav_lanes = "", ()
    try:
      if sm.alive.get("navInstruction", False) or (hasattr(sm, "alive") and sm.alive["navInstruction"]):
        nav = sm["navInstruction"]
        mtype = str(nav.maneuverType or "")
        desire = desire_to_nav(mtype, str(nav.maneuverModifier or ""))
        dist = float(nav.maneuverDistance)
        lanes = tuple(Lane(bool(ln.active), tuple(str(d) for d in ln.directions)) for ln in nav.lanes)
        if desire != "none" or lanes:
          # navd publishes at 1 Hz. At 120 km/h that is 33 m between updates.
          dist -= self._nav_age_s(sm) * max(0.0, float(sm["carState"].vEgo))
          self._nav_modifier, self._nav_lanes = str(nav.maneuverModifier or ""), lanes
          return desire, dist, mtype
    except Exception:
      pass
    if not self.planner.enable_nav or self.params is None or lat is None or lon is None:
      return desire, dist, mtype
    try:
      dest = self.params.get("NavDestination")
    except Exception:
      dest = None
    if not dest:
      self._route = self._dest = None
      return desire, dist, mtype
    key = (round(float(dest["latitude"]), 5), round(float(dest["longitude"]), 5))
    if self._dest != key:
      self._dest = key
      self._start_route(key, lat, lon, float(dest["latitude"]), float(dest["longitude"]))
    if self._route is None:
      return desire, dist, mtype
    inst = self.router.instruction_at(self._route, lat, lon)
    if inst.get("valid"):
      self._nav_modifier = str(inst.get("maneuverModifier", ""))
      return str(inst.get("desire", "none")), float(inst.get("maneuverDistance", float("inf"))), str(inst.get("maneuverType", ""))
    return desire, dist, mtype

  @staticmethod
  def _siren_heard(sm) -> bool:
    try:
      age = (sm.logMonoTime["carState"] - sm.logMonoTime["helioraSiren"]) * 1e-9
      return bool(sm.seen["helioraSiren"] and age < SIREN_MAX_AGE_S and sm["helioraSiren"].heard)
    except Exception:
      return False

  @staticmethod
  def _view(sm) -> View:
    try:
      age = (sm.logMonoTime["carState"] - sm.logMonoTime["helioraVisibility"]) * 1e-9
      if sm.seen["helioraVisibility"] and age < VIEW_MAX_AGE_S:
        return View(sm["helioraVisibility"].view.raw)
    except Exception:
      pass
    return View.good

  @staticmethod
  def _nav_age_s(sm) -> float:
    try:
      age = (sm.logMonoTime["carState"] - sm.logMonoTime["navInstruction"]) * 1e-9
      return min(2.0, max(0.0, float(age)))
    except Exception:
      return 0.0

  def build_inputs(self, sm) -> FSDInputs:
    cs = sm["carState"]
    inp = FSDInputs(stock_plan=True)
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
      if cs.steeringPressed and abs(cs.steeringTorque) > 0.0:
        inp.driver_steer = "left" if cs.steeringTorque > 0.0 else "right"
      inp.t_s = float(sm.logMonoTime["carState"]) * 1e-9
    except Exception:
      pass
    try:
      gear = str(cs.gearShifter)
      inp.in_park = "park" in gear.lower()
      inp.gear_drive = "drive" in gear.lower() or gear.lower() in ("drive", "d")
    except Exception:
      inp.gear_drive = True

    p = self.params
    if p is not None:
      can_light = _pint(p, "HelioraDASTrafficLight", TL_NONE)
      sl = _pfloat(p, "HelioraDASStopLineM", 0.0)
      inp.stop_line_m = sl if sl > 0.0 else float("inf")
      inp.wipers_active = _pbool(p, "HelioraWipersActive", False)
      inp.posted_limit_kph = float(_pint(p, "HelioraUAEFusedLimitKph", 0) or _pint(p, "HelioraUAESpeedLimitKph", 0))
      fused_kph = _pint(p, "HelioraUAEFusedLimitKph", 0)
      if _pbool(p, "HelioraUAESchoolZoneControl", False) and fused_kph in (30, 40):
        inp.school_zone, inp.school_zone_kph = True, float(fused_kph)
      sign = ""
      try:
        raw = p.get("HelioraUAEActiveAdvisory", return_default=True)
        sign = (raw.decode() if isinstance(raw, (bytes, bytearray)) else str(raw or "")).lower()
      except Exception:
        sign = ""
      das_stop = _pbool(p, "HelioraDASStopSign", False)
      if self._das_freeze.update(PLANNER_DT_S, inp.v_ego, inp.stop_line_m):
        # The distance no longer follows the car, so DAS_road has stopped arriving.
        can_light, das_stop, inp.stop_line_m = TL_NONE, False, float("inf")
      if can_light == TL_NONE and _pbool(p, "HelioraDASTrafficLightAhead", False):
        # DAS_status2 named a traffic-light stop line before DAS_road color settled.
        can_light = TL_RED
      # As in sunnypilot, the driving model stops for lights and signs that only the camera sees. It is already
      # part of the stock plan. lightd reads red at green lights and on empty roads, so nothing here uses it.
      inp.traffic_light = can_light
      inp.stop_sign = "stop" in sign or das_stop
      inp.give_way = "give way" in sign or "yield" in sign
      inp.school_bus = "school bus" in sign
      inp.fog = "fog" in sign
      inp.emergency_vehicle = "emergency" in sign
      inp.hazards_ahead = "hazard" in sign
      inp.das_fcw = _pbool(p, "HelioraDASFcw", False)
      inp.das_side_left = _pbool(p, "HelioraDASSideLeft", False)
      inp.das_side_right = _pbool(p, "HelioraDASSideRight", False)
      inp.das_cross_left = _pbool(p, "HelioraDASCrossLeft", False)
      inp.das_cross_right = _pbool(p, "HelioraDASCrossRight", False)
      inp.stalk_left = _pbool(p, "HelioraStalkLeft", False)
      inp.stalk_right = _pbool(p, "HelioraStalkRight", False)

    try:
      radar = sm["radarState"]
      lead = radar.leadOne
      inp.lead_present = bool(lead.present)
      if lead.present:
        inp.lead_d_rel = float(lead.dRel)
        inp.lead_v = float(lead.vLead)
        inp.lead_stationary = abs(float(lead.vLead)) < 0.8
        # Past a no-overtaking sign a slow lead is simply followed
        no_overtaking = p is not None and "no_overtaking" in _pstr(p, "HelioraUAESignContext").split(",")
        inp.slower_lead = float(lead.vLead) < inp.v_ego - 2.0 and not no_overtaking
      lead2 = radar.leadTwo
      inp.lead_two_present = bool(lead2.present)
      if lead2.present:
        inp.lead_two_d_rel = float(lead2.dRel)
        inp.lead_two_v = float(lead2.vLead)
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
        y = [float(ln.y[0]) for ln in mv.laneLines]
        edges = [float(e.y[0]) if len(e.y) else None for e in mv.roadEdges] if len(mv.roadEdges) >= 2 else [None, None]
        stds = [float(s) for s in mv.roadEdgeStds] if len(mv.roadEdgeStds) >= 2 else [None, None]
        inp.nav_lane_left_ok = adjacent_lane_ok(y[1], y[0], edges[0], stds[0])
        inp.nav_lane_right_ok = adjacent_lane_ok(y[2], y[3], edges[1], stds[1])
        self._lanes_ahead(sm, inp, mv)
      inp.lane_change_active = str(mv.meta.laneChangeState) == "laneChangeStarting"
      # VRU proxy: e2e wants to stop with no vehicle lead
      if inp.model_should_stop and not inp.lead_present and inp.v_ego < 15.0:
        inp.pedestrian_in_path = True
    except Exception:
      pass

    if (road := self.road_obstacles) is not None and road.sure:
      kinds = {o.cls for o in road.in_way}
      inp.cone_in_path, inp.debris_in_path = "cone" in kinds, "debris" in kinds
      inp.roadworks = road.in_zone
      inp.lane_to_left = inp.lane_to_left and road.side_free(1.0)
      inp.lane_to_right = inp.lane_to_right and road.side_free(-1.0)

    try:
      inp.v_cruise = float(cs.vCruise) * KPH_TO_MS
    except Exception:
      pass

    try:
      dm = sm["driverMonitoringState"]
      inp.dm_no_response = bool(dm.noResponseForceDecel)
    except Exception:
      pass

    self._tesla_sides(sm, inp)
    try:
      if sm.alive.get("helioraMultiCamState", False) or (hasattr(sm, "alive") and sm.alive["helioraMultiCamState"]):
        mc = sm["helioraMultiCamState"]
        inp.side_cam_left_threat = bool(mc.leftLaneChangeBlocked) or float(mc.leftThreatScale) > 0.6
        inp.side_cam_right_threat = bool(mc.rightLaneChangeBlocked) or float(mc.rightThreatScale) > 0.6
        if mc.leftLaneChangeBlocked:
          inp.left_blindspot = True
        if mc.rightLaneChangeBlocked:
          inp.right_blindspot = True
    except Exception:
      pass

    inp.siren = self._siren_heard(sm)
    inp.view = self._view(sm)

    if self._fleet is not None:
      refresh = False
      if self.params is not None:
        try:
          refresh = bool(self.params.get("HelioraTeslaFleetRefreshNow", return_default=True))
          if refresh:
            self.params.put_bool("HelioraTeslaFleetRefreshNow", False)
        except Exception:
          refresh = False
      self._fleet.note_vehicle_state(in_park=bool(inp.in_park), refresh=refresh)

    gps = self._gps(sm)
    lat = lon = None
    if gps is not None:
      lat, lon = gps
      ctx = self.map_index.query(lat, lon)
      inp.toll_gantry = bool(ctx.near_toll_gate)
      inp.no_lane_change_zone = bool(ctx.in_no_lane_change_zone)
      # Mapped roundabouts slow the car whether or not they are a route maneuver (as in v5).
      inp.roundabout = bool(ctx.near_roundabout)
      if ctx.near_roundabout:
        # Left blind spot only. A lead ahead near a roundabout is not traffic from the left.
        inp.roundabout_left_occupied = bool(inp.left_blindspot)
      if ctx.in_school_zone:
        kph = active_school_limit_kph(resolve_emirate(lat, lon), dt.datetime.now(UAE_TZ), ctx.school_zone_limit_kph, inp.posted_limit_kph, inp.v_ego)
        if kph > 0.0:
          inp.school_zone, inp.school_zone_kph = True, kph
      self._roundabout(sm, inp, ctx.roundabout_distance_m)
    else:
      self.roundabout.reset()

    desire, dist, mtype = self._nav(sm, lat, lon)
    # Tesla screen nav wins when HelioraTeslaNav is on and a map frame was seen
    if self.params is not None and _pbool(self.params, "HelioraTeslaNav", False) and _pbool(self.params, "HelioraTeslaNavSeen", False):
      t_active = _pbool(self.params, "HelioraTeslaNavActive", False)
      t_dist = _pfloat(self.params, "HelioraTeslaNextBranchM", 0.0)
      t_left = _pbool(self.params, "HelioraTeslaNextLeft", False)
      t_right = _pbool(self.params, "HelioraTeslaNextRight", False)
      if t_active or t_dist > 0.0:
        self._nav_modifier, self._nav_lanes = "", ()
        dist = t_dist if t_dist > 0.0 else dist
        if t_right and not t_left:
          desire, mtype = "turnRight", "off ramp"
        elif t_left and not t_right:
          desire, mtype = "turnLeft", "off ramp"
        map_lim = float(_pint(self.params, "HelioraTeslaMapSpeedKph", 0))
        if map_lim > 0.0 and (inp.posted_limit_kph <= 0.0 or map_lim < inp.posted_limit_kph):
          inp.posted_limit_kph = map_lim
    if self.map_fusion_enabled and self._fusion is not None and lat is not None:
      dest_ll = None
      try:
        dest = self.params.get("NavDestination") if self.params is not None else None
        if dest:
          dest_ll = (float(dest["latitude"]), float(dest["longitude"]))
      except Exception:
        dest_ll = None
      if dest_ll is None and self.params is not None:
        try:
          raw = self.params.get("HelioraWazeDeepLink", return_default=True)
          link = raw.decode() if isinstance(raw, (bytes, bytearray)) else str(raw or "")
          dest_ll = parse_waze_deeplink(link)
        except Exception:
          dest_ll = None
      if dest_ll is None and self.params is not None:
        try:
          flat = float(self.params.get("HelioraTeslaFleetDestLat", return_default=True) or 0.0)
          flon = float(self.params.get("HelioraTeslaFleetDestLon", return_default=True) or 0.0)
          if abs(flat) > 0.1 and abs(flon) > 0.1:
            dest_ll = (flat, flon)
        except Exception:
          pass
      now = time.monotonic()
      if (self._fused is None or now - self._fusion_t > 5.0) and not self._fusion_busy:
        self._fusion_busy = True
        self._fusion_t = now
        threading.Thread(target=self._refresh_fusion, args=(lat, lon, dest_ll), daemon=True).start()
      fused = advance(self._fused, lat, lon) if self._fused is not None and lat is not None and lon is not None else None
      if fused is not None:
        if fused.v_cap_kph > 0.0:
          inp.map_v_cap_kph = fused.v_cap_kph
          if inp.posted_limit_kph <= 0.0 or fused.v_cap_kph < inp.posted_limit_kph:
            inp.posted_limit_kph = fused.v_cap_kph if fused.speed_limit_kph <= 0.0 else min(
              fused.speed_limit_kph, fused.v_cap_kph if fused.v_cap_kph > 0.0 else fused.speed_limit_kph
            )
        if fused.speed_limit_kph > 0.0 and (inp.posted_limit_kph <= 0.0 or fused.speed_limit_kph < inp.posted_limit_kph):
          inp.posted_limit_kph = fused.speed_limit_kph
        if fused.cameras and min(c.distance_m for c in fused.cameras) < 250.0:
          inp.map_camera_ahead = True
        if fused.incidents:
          near = min(fused.incidents, key=lambda i: i.distance_m)
          if near.distance_m < 300.0:
            inp.map_incident = near.kind
        inp.map_advisory = fused.advisory
        if fused.lane_desire and fused.lane_desire != "none" and (desire == "none" or not desire):
          inp.map_lane_desire = fused.lane_desire
          if fused.next_maneuver is not None:
            dist = fused.next_maneuver.distance_m
            mtype = fused.next_maneuver.maneuver_type
        if fused.next_maneuver is not None and (desire == "none" or desire == ""):
          desire = desire_to_nav(fused.next_maneuver.maneuver_type, fused.next_maneuver.modifier)
          dist = fused.next_maneuver.distance_m
          mtype = fused.next_maneuver.maneuver_type
          self._nav_modifier = fused.next_maneuver.modifier
        if self.params is not None:
          try:
            self.params.put("HelioraMapFusionAdvisory", fused.advisory or "")
            self.params.put("HelioraMapFusionLimitKph", int(round(fused.speed_limit_kph or 0)))
            self.params.put_bool("HelioraMapFusionOffline", bool(fused.offline))
          except Exception:
            pass
    inp.nav_desire = desire
    inp.nav_maneuver_m = dist
    inp.nav_maneuver_type = mtype
    inp.nav_modifier = self._nav_modifier
    inp.nav_lanes = self._nav_lanes
    # Ramps and forks also map to turn desires, but they cross no traffic.
    inp.unprotected_turn = desire in ("turnLeft", "turnRight") and dist < 50.0 and mtype in UNPROTECTED_TYPES
    inp.u_turn = "uturn" in (mtype or "").lower()
    inp.merge = dist < MERGE_ZONE_M and (mtype in ("merge", "fork", "on ramp") or "merge" in (mtype or ""))
    return inp

  def _lanes_ahead(self, sm, inp: FSDInputs, mv) -> None:
    lines = mv.laneLines
    x = list(lines[1].x)
    if str(mv.meta.laneChangeState) in ("laneChangeStarting", "laneChangeFinishing"):
      self._lane_end = LaneEnd()  # the lines are about to be those of another lane
    inp.lane_end_m = self._lane_end.update(lane_end_m(x, lines[1].y, lines[2].y, mv.laneLineProbs), inp.v_ego, PLANNER_DT_S)
    if not sm.alive.get("helioraObjectTracks", False) or _age_s(sm, "helioraObjectTracks") > TRACKS_MAX_AGE_S:
      return
    msg = sm["helioraObjectTracks"]
    inp.front_measured = bool(msg.available)
    left, right = (front_car(msg.tracks, x, lines[a].y, lines[b].y) if there else None
                   for a, b, there in ((1, 0, inp.lane_to_left), (2, 3, inp.lane_to_right)))
    inp.front_left = self._fronts[0].update(left, inp.v_ego, PLANNER_DT_S)
    inp.front_right = self._fronts[1].update(right, inp.v_ego, PLANNER_DT_S)

  @staticmethod
  def _tesla_sides(sm, inp: FSDInputs) -> None:
    """What Tesla says about the lanes beside us. Anything but a fresh answer means that nobody knows."""
    inp.left_known = inp.right_known = inp.tesla_lane_left = False
    try:
      if not sm.alive.get("helioraMultiCamState", False) or _age_s(sm, "helioraMultiCamState") > SIDE_MAX_AGE_S:
        return
      mc = sm["helioraMultiCamState"]
      if mc.canVisionActive:
        inp.left_known = mc.leftBlindspotLevel != BLIND_SPOT_UNAVAILABLE
        inp.right_known = mc.rightBlindspotLevel != BLIND_SPOT_UNAVAILABLE
        inp.tesla_lane_left = mc.autoLaneChangeState in TESLA_LANE["left"]
    except Exception:
      cloudlog.exception("Heliora: no blind spot signal")

  def _roundabout(self, sm, inp: FSDInputs, distance_m: float) -> None:
    try:
      actors = actors_from_tracks(sm["helioraObjectTracks"]) if sm.alive["helioraObjectTracks"] else []
    except Exception:
      actors = []
    advice = self.roundabout.update(time.monotonic(), inp.v_ego, distance_m, actors, posted_kph=inp.posted_limit_kph)
    inp.roundabout_advisory = advice.advisory
    # Always on while HelioraUAE is on. The shipped libparams still carries HelioraUAERoundaboutYield default "0",
    # so reading that key would leave mapped roundabouts that are not route maneuvers with no monitor braking.
    if self.params is not None and _pbool(self.params, "HelioraUAE", True):
      inp.roundabout_a_max, inp.roundabout_should_stop = advice.a_max, advice.should_stop

  def _refresh_fusion(self, lat: float, lon: float, dest_ll: tuple[float, float] | None) -> None:
    try:
      if self._fusion is not None:
        self._fused = self._fusion.update(lat, lon, dest_ll)
    except Exception:
      pass
    finally:
      self._fusion_busy = False

  @staticmethod
  def _is_engaged(sm) -> bool:
    try:
      return bool(sm["selfdriveState"].enabled)
    except (KeyError, AttributeError):
      return False

  def _start_route(self, key: tuple[float, float], lat: float, lon: float, dest_lat: float, dest_lon: float) -> None:
    """A route across the full graph can take seconds, and this runs in the planner loop, so work it out on the side."""
    self._route = None

    def work():
      plan = self.router.route(lat, lon, dest_lat, dest_lon)
      if self._dest == key:  # the destination may have changed meanwhile
        self._route = plan

    self._route_thread = threading.Thread(target=work, daemon=True)
    self._route_thread.start()

  def _show(self, advisory: str) -> None:
    """Clears it as well, or the last message stays on screen for the rest of the drive."""
    if self.params is not None and advisory != self._last_advisory and (advisory or self._last_advisory is not None):
      self._last_advisory = advisory
      self.params.put("HelioraFSDAdvisory", advisory)

  def junction(self, sm) -> tuple[str, bool]:
    """Which way we turn, from the indicator or else the route, and whether Tesla sees a traffic light with a color."""
    CS = sm["carState"]
    turn = self._route_turn if CS.leftBlinker == CS.rightBlinker else "left" if CS.leftBlinker else "right"
    return turn, _pint(self.params, "HelioraDASTrafficLight", TL_NONE) != TL_NONE or _pbool(self.params, "HelioraDASTrafficLightAhead")

  def update(self, sm) -> FSDOutputs:
    self.refresh_params()
    if not self.enabled:
      self._route_turn = ""
      self.last_outputs = FSDOutputs()
      self._show(self.notice)
      return self.last_outputs
    engaged = self._is_engaged(sm)
    if self._engaged and not engaged:
      self.planner.on_disengage()
    self._engaged = engaged
    inp = self.build_inputs(sm)
    self._route_turn = {"turnLeft": "left", "turnRight": "right"}.get(inp.nav_desire, "") if inp.unprotected_turn else ""
    self.last_outputs = self.planner.update(inp)
    try:
      if self._green_light.update(sm) and self.planner.enable_traffic:
        self.last_outputs.green_chime = True
        self.planner._green_chime_armed = False  # one chime, whether Tesla or the driving model sees the green first
      elif self.last_outputs.green_chime:
        self._green_light.consumed = True
    except Exception:
      cloudlog.exception("Heliora green light alert failed")
    if self.params is not None:
      try:
        self._show(self.notice or self.last_outputs.advisory)
        if self.last_outputs.green_chime:
          self.params.put_bool("HelioraFSDGreenChimeNow", True)
        if self.last_outputs.lane_change_chime:
          self.params.put_bool("HelioraFSDLaneChangeChimeNow", True)
        self.params.put("HelioraFSDDesire", self.last_outputs.desire)
        # Proposal is announced; desire_helper still requires the indicator before steering. "hold": the indicator is not for a lane change.
        proposal = self.last_outputs.proposed_lane_change
        hold = self.last_outputs.hold_indicator or (proposal == "none" and self.last_outputs.indicator_is_for_route)
        self.params.put("HelioraFSDAutoLaneChangeDir", "hold" if hold else proposal)
        self.params.put("HelioraFSDLaneChangeProposal", self.last_outputs.proposed_lane_change)
      except Exception:
        pass
    return self.last_outputs


def apply_longitudinal(a_stock: float, should_stop_stock: bool, out: FSDOutputs) -> tuple[float, bool]:
  """Take the more conservative of stock planner and FSD overlay."""
  a = a_stock
  stop = should_stop_stock
  # Stock MPC already follows leads. FSD follow-gap alone must not rewrite that plan.
  reasons = set(out.reasons or [])
  # Stock longitudinal MPC already handles lead follow, stationary leads, and model stops.
  comfort_only = reasons <= STOCK_HANDLED
  if comfort_only:
    return float(a), bool(stop)
  if math.isfinite(out.a_target) and out.a_target < a:
    a = out.a_target
  if out.should_stop:
    stop = True
  if math.isfinite(out.v_cap_ms) and math.isfinite(out.a_target) and out.a_target < 0.0:
    a = min(a, out.a_target)
  return float(a), bool(stop)
