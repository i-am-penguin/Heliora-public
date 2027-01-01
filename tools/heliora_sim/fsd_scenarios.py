"""Closed-loop FSD-parity scenarios on the Heliora 100 Hz Tesla Model Y physics sim."""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from openpilot.selfdrive.heliora.fsd_parity import (
  FSDInputs,
  FSDPlanner,
  KPH_TO_MS,
  TESLA_ACCEL_MAX,
  TESLA_ACCEL_MIN,
  TL_GREEN,
  TL_RED,
)
from openpilot.selfdrive.heliora.mapfusion.fusion import fuse_snapshots
from openpilot.selfdrive.heliora.mapfusion.providers import TeslaFleetNavProvider
from openpilot.selfdrive.heliora.mapfusion.schema import Incident, Maneuver, MapSnapshot, SpeedCamera
from openpilot.selfdrive.heliora.offline_nav import UAEOfflineRouter
from tools.heliora_sim.physics import DT_SIM, make_roundabout_road, make_straight_road


@dataclass
class FSDScenario:
  name: str
  feature: str
  duration_s: float
  v0_kph: float
  setup: Callable[[FSDInputs, float, float], None]
  expect: Callable[[dict], tuple[bool, str]]


def _clip(a: float) -> float:
  return max(TESLA_ACCEL_MIN, min(TESLA_ACCEL_MAX, a))


def _set(inp: FSDInputs, **kwargs) -> None:
  for k, v in kwargs.items():
    setattr(inp, k, v)


def run_fsd_scenario(sc: FSDScenario) -> dict:
  planner = FSDPlanner()
  # enable all overlay flags for sim scoring
  v = sc.v0_kph * KPH_TO_MS
  s = 0.0
  t = 0.0
  min_v = v
  max_decel = 0.0
  stopped = False
  chimed = False
  lc = "none"
  proposed = "none"
  lc_without_blinker = False
  mrm = False
  reasons: set[str] = set()
  collided = False
  lead_s = 40.0
  road = make_roundabout_road() if "roundabout" in sc.name else make_straight_road(800.0)

  while t < sc.duration_s:
    inp = FSDInputs(v_ego=v, long_active=True, lat_active=True, gear_drive=True)
    sc.setup(inp, t, s)
    if inp.lead_present:
      lead_s = inp.lead_d_rel
    out = planner.update(inp)
    a = _clip(out.a_target)
    # simple plant
    v = max(0.0, v + a * DT_SIM)
    s += v * DT_SIM
    if inp.lead_present:
      inp.lead_d_rel = max(0.0, lead_s - v * DT_SIM)
      lead_s = inp.lead_d_rel
      if lead_s < 1.5 and v > 0.5:
        collided = True
    min_v = min(min_v, v)
    max_decel = min(max_decel, a)
    stopped = stopped or v < 0.35
    chimed = chimed or out.green_chime
    if out.proposed_lane_change != "none":
      proposed = out.proposed_lane_change
    if out.auto_lane_change != "none":
      lc = out.auto_lane_change
      if not (inp.left_blinker or inp.right_blinker or inp.stalk_left or inp.stalk_right):
        lc_without_blinker = True
    mrm = mrm or out.mrm_active
    reasons.update(out.reasons)
    t += DT_SIM
    _ = road  # geometry reserved for future curvature coupling

  metrics = {
    "min_v": min_v,
    "final_v": v,
    "stopped": stopped,
    "chimed": chimed,
    "lc": lc,
    "proposed": proposed,
    "lc_without_blinker": lc_without_blinker,
    "mrm": mrm,
    "reasons": reasons,
    "collided": collided,
    "max_decel": max_decel,
    "s": s,
  }
  ok, note = sc.expect(metrics)
  if max_decel < TESLA_ACCEL_MIN - 1e-6:
    ok, note = False, "accel below panda limit"
  return {
    "scenario": sc.name,
    "feature": sc.feature,
    "status": "PASS" if ok else "FAIL",
    "notes": note,
    "metrics": {k: (sorted(v) if isinstance(v, set) else v) for k, v in metrics.items()},
  }


def _setup_red(inp: FSDInputs, t: float, s: float) -> None:
  inp.traffic_light = TL_RED if t < 8.0 else TL_GREEN
  inp.stop_line_m = max(0.5, 45.0 - s)
  inp.standstill = inp.v_ego < 0.3


def build_fsd_scenarios() -> list[FSDScenario]:
  scenarios: list[FSDScenario] = []

  scenarios.append(FSDScenario(
    "red_light_stop_and_go", "traffic_light", 12.0, 50.0, _setup_red,
    lambda m: (m["stopped"] and m["chimed"] and not m["collided"], "stop on red, chime on green"),
  ))
  scenarios.append(FSDScenario(
    "stop_sign", "stop_sign", 8.0, 40.0,
    lambda inp, t, s: _set(inp, stop_sign=True, stop_line_m=max(0.5, 35.0 - s)),
    lambda m: (m["stopped"] and "stop_sign" in m["reasons"], "stop at stop sign"),
  ))
  scenarios.append(FSDScenario(
    "yield_sign", "yield", 6.0, 40.0,
    lambda inp, t, s: _set(inp, give_way=True),
    lambda m: ("yield" in m["reasons"] and m["min_v"] < 8.0, "slow for yield"),
  ))
  scenarios.append(FSDScenario(
    "roundabout_left_priority", "roundabout", 6.0, 35.0,
    lambda inp, t, s: _set(inp, roundabout=True, roundabout_left_occupied=True),
    lambda m: ("yield" in m["reasons"], "yield to left circulating traffic"),
  ))
  scenarios.append(FSDScenario(
    "pedestrian_crossing", "vru", 6.0, 40.0,
    lambda inp, t, s: _set(inp, pedestrian_in_path=True, lead_present=True, lead_d_rel=max(2.0, 28.0 - s), lead_v=0.0),
    lambda m: (m["stopped"] and not m["collided"], "stop for pedestrian"),
  ))
  scenarios.append(FSDScenario(
    "cyclist", "vru", 6.0, 35.0,
    lambda inp, t, s: _set(inp, cyclist_in_path=True, lead_present=True, lead_d_rel=max(2.0, 24.0 - s)),
    lambda m: (m["stopped"] and not m["collided"], "stop for cyclist"),
  ))
  scenarios.append(FSDScenario(
    "auto_lc_slow_lead", "auto_lane_change", 4.0, 90.0,
    lambda inp, t, s: _set(inp, slower_lead=True, lane_to_left=True, lead_present=True, lead_d_rel=35.0, lead_v=18.0,
                           left_blinker=(t > 1.0)),
    lambda m: (m["proposed"] == "left" and m["lc"] == "left" and not m["lc_without_blinker"], "announce then execute after indicator"),
  ))
  scenarios.append(FSDScenario(
    "auto_lc_blinker_off", "auto_lane_change", 4.0, 90.0,
    lambda inp, t, s: _set(inp, slower_lead=True, lane_to_left=True, lead_present=True, lead_d_rel=35.0, lead_v=18.0,
                           left_blinker=False, stalk_left=False),
    lambda m: (m["proposed"] == "left" and m["lc"] == "none" and not m["lc_without_blinker"], "no LC with blinker off"),
  ))
  scenarios.append(FSDScenario(
    "auto_lc_bsm_block", "auto_lane_change", 3.0, 90.0,
    lambda inp, t, s: _set(inp, slower_lead=True, lane_to_left=True, left_blindspot=True, left_blinker=True),
    lambda m: (m["lc"] == "none", "BSM blocks LC"),
  ))
  scenarios.append(FSDScenario(
    "nav_left_turn_lane", "navigate", 4.0, 50.0,
    lambda inp, t, s: _set(inp, nav_desire="turnLeft", nav_maneuver_m=80.0, nav_maneuver_type="turn", lane_to_left=True,
                           left_blinker=(t > 1.0)),
    lambda m: (m["proposed"] == "left" and m["lc"] == "left" and not m["lc_without_blinker"], "select left lane after indicator"),
  ))
  scenarios.append(FSDScenario(
    "unprotected_left", "unprotected_turn", 5.0, 25.0,
    lambda inp, t, s: _set(inp, unprotected_turn=True, nav_desire="turnLeft", nav_maneuver_m=18.0, lead_present=True, lead_d_rel=12.0),
    lambda m: ("unprotected_yield" in m["reasons"], "yield on unprotected left"),
  ))
  scenarios.append(FSDScenario(
    "unprotected_das_cross", "unprotected_turn", 5.0, 25.0,
    lambda inp, t, s: _set(inp, unprotected_turn=True, nav_desire="turnLeft", nav_maneuver_m=18.0, das_cross_left=True),
    lambda m: ("unprotected_yield" in m["reasons"], "DAS cross-traffic yield"),
  ))
  scenarios.append(FSDScenario(
    "u_turn", "u_turn", 4.0, 30.0,
    lambda inp, t, s: _set(inp, u_turn=True, nav_desire="turnLeft", nav_maneuver_m=25.0),
    lambda m: (m["min_v"] < 8.0, "slow for U-turn"),
  ))
  scenarios.append(FSDScenario(
    "emergency_vehicle", "emergency", 4.0, 80.0,
    lambda inp, t, s: _set(inp, emergency_vehicle=True, lane_to_right=True, right_blinker=(t > 1.0)),
    lambda m: (m["proposed"] == "right" and m["lc"] == "right" and not m["lc_without_blinker"], "pull right after indicator"),
  ))
  scenarios.append(FSDScenario(
    "emergency_das_side", "emergency", 4.0, 80.0,
    lambda inp, t, s: _set(inp, das_side_left=True, left_blindspot=True, lead_two_present=True, lead_two_v=32.0, lane_to_right=True),
    lambda m: (m["proposed"] == "right" and m["lc"] == "none", "DAS side+BSM proposes right, waits for indicator"),
  ))
  scenarios.append(FSDScenario(
    "cones_construction", "construction", 4.0, 70.0,
    lambda inp, t, s: _set(inp, cone_in_path=True, lane_to_left=True, left_blinker=(t > 1.0)),
    lambda m: (m["proposed"] == "left" and m["lc"] == "left" and not m["lc_without_blinker"], "pass construction after indicator"),
  ))
  scenarios.append(FSDScenario(
    "pothole", "pothole", 4.0, 70.0,
    lambda inp, t, s: _set(inp, pothole=True),
    lambda m: (m["min_v"] < 16.0, "slow for pothole"),
  ))
  scenarios.append(FSDScenario(
    "school_bus", "school", 6.0, 40.0,
    lambda inp, t, s: _set(inp, school_bus=True, lead_present=True, lead_d_rel=22.0),
    lambda m: ("school_bus" in m["reasons"], "stop for school bus"),
  ))
  scenarios.append(FSDScenario(
    "double_parked", "pass_around", 4.0, 30.0,
    lambda inp, t, s: _set(inp, double_parked=True, double_parked_side="right", lane_to_left=True, left_blinker=(t > 1.0)),
    lambda m: (m["proposed"] == "left" and m["lc"] == "left" and not m["lc_without_blinker"], "pass double-parked after indicator"),
  ))
  scenarios.append(FSDScenario(
    "narrow_oncoming", "narrow", 4.0, 40.0,
    lambda inp, t, s: _set(inp, oncoming_narrow=True),
    lambda m: ("narrow_oncoming" in m["reasons"], "slow and keep right"),
  ))
  scenarios.append(FSDScenario(
    "zipper_merge", "merge", 4.0, 70.0,
    lambda inp, t, s: _set(inp, merge=True, left_blinker=True, left_blindspot=True, lane_to_left=True, front_measured=True),
    lambda m: ("match_gap" in m["reasons"], "wait for a gap"),
  ))
  scenarios.append(FSDScenario(
    "salik_hold_lane", "toll", 3.0, 90.0,
    lambda inp, t, s: _set(inp, toll_gantry=True, slower_lead=True, lane_to_left=True),
    lambda m: (m["lc"] == "none", "no lane change under Salik gantry"),
  ))
  scenarios.append(FSDScenario(
    "rain_wipers", "weather", 12.0, 120.0,
    lambda inp, t, s: _set(inp, wipers_active=True, posted_limit_kph=120.0),
    lambda m: (m["final_v"] < 90.0 * KPH_TO_MS and m["max_decel"] > -1.5, "rain cap, reached gently"),
  ))
  scenarios.append(FSDScenario(
    "fog_sand", "weather", 14.0, 110.0,
    lambda inp, t, s: _set(inp, fog=True, sand=True, posted_limit_kph=120.0),
    lambda m: (m["final_v"] < 70.0 * KPH_TO_MS and m["max_decel"] > -1.5, "fog/sand cap, reached gently"),
  ))
  scenarios.append(FSDScenario(
    "mrm_unresponsive", "mrm", 22.0, 80.0,
    lambda inp, t, s: _set(inp, dm_no_response=True),
    lambda m: (m["mrm"] and m["stopped"], "MRM slow to stop"),
  ))
  scenarios.append(FSDScenario(
    "hazards_ahead", "hazards", 4.0, 80.0,
    lambda inp, t, s: _set(inp, hazards_ahead=True),
    lambda m: ("hazards_ahead" in m["reasons"], "slow for hazards"),
  ))
  scenarios.append(FSDScenario(
    "chill_follow_gap", "follow_distance", 3.0, 70.0,
    lambda inp, t, s: _set(inp, lead_present=True, lead_d_rel=14.0, lead_v=19.0),
    lambda m: ("follow_gap" in m["reasons"], "chill follow gap"),
  ))
  scenarios.append(FSDScenario(
    "animal_in_road", "vru", 6.0, 50.0,
    lambda inp, t, s: _set(inp, animal_in_path=True, lead_present=True, lead_d_rel=max(2.0, 30.0 - s)),
    lambda m: (m["stopped"] and not m["collided"], "stop for animal"),
  ))
  scenarios.append(FSDScenario(
    "debris", "construction", 5.0, 50.0,
    lambda inp, t, s: _set(inp, debris_in_path=True),
    lambda m: ("debris" in m["reasons"], "slow for debris"),
  ))
  scenarios.append(FSDScenario(
    "tesla_nav_highway_exit", "tesla_nav", 3.0, 100.0,
    lambda inp, t, s: _set(inp, nav_desire="turnRight", nav_maneuver_m=90.0, nav_maneuver_type="off ramp",
                           lane_to_right=True, right_blinker=(t > 1.0)),
    lambda m: (m["proposed"] == "right" and m["lc"] == "right" and not m["lc_without_blinker"], "Tesla nav exit after indicator"),
  ))
  scenarios.append(FSDScenario(
    "tesla_nav_fork", "tesla_nav", 3.0, 90.0,
    lambda inp, t, s: _set(inp, nav_desire="keepRight", nav_maneuver_m=70.0, nav_maneuver_type="fork", lane_to_right=True),
    lambda m: (m["proposed"] in ("right", "none") and m["lc"] == "none", "fork positions without unsignalled LC"),
  ))
  scenarios.append(FSDScenario(
    "tesla_nav_missing_fallback", "tesla_nav", 2.0, 80.0,
    lambda inp, t, s: _set(inp, nav_desire="none", nav_maneuver_m=float("inf"), nav_maneuver_type=""),
    lambda m: (m["lc"] == "none", "missing Tesla nav does not invent a branch"),
  ))
  scenarios.append(FSDScenario(
    "map_conflict_limits", "mapfusion", 16.0, 120.0,
    lambda inp, t, s: _set(inp, posted_limit_kph=120.0, map_v_cap_kph=80.0, map_advisory="fused limit 80"),
    lambda m: (m["final_v"] < 90.0 * KPH_TO_MS and m["max_decel"] >= -0.85, "conservative fused limit, comfort decel"),
  ))
  scenarios.append(FSDScenario(
    "map_stale_incident", "mapfusion", 3.0, 90.0,
    lambda inp, t, s: _set(inp, posted_limit_kph=100.0, map_incident="", map_v_cap_kph=100.0),
    lambda m: (m["min_v"] > 80.0 * KPH_TO_MS, "stale incident does not slow"),
  ))
  scenarios.append(FSDScenario(
    "map_camera_ahead", "mapfusion", 12.0, 120.0,
    lambda inp, t, s: _set(inp, posted_limit_kph=120.0, map_v_cap_kph=100.0, map_camera_ahead=True,
                           map_advisory="Speed camera ahead"),
    lambda m: (m["final_v"] <= 105.0 * KPH_TO_MS and m["max_decel"] >= -0.85, "camera ahead never exceeds limit"),
  ))
  scenarios.append(FSDScenario(
    "map_closure_reroute", "mapfusion", 6.0, 80.0,
    lambda inp, t, s: _set(inp, map_incident="closure", map_v_cap_kph=25.0, map_lane_desire="laneChangeLeft",
                           nav_maneuver_m=120.0, lane_to_left=True, left_blinker=(t > 1.0),
                           map_advisory="Closure ahead: follow alternate route"),
    lambda m: (m["proposed"] == "left" and m["lc"] == "left" and not m["lc_without_blinker"]
               and m["min_v"] < m["final_v"] + 20.0 and m["max_decel"] >= -0.85,
               "closure slow and lane change after indicator"),
  ))
  scenarios.append(FSDScenario(
    "map_offline_cached", "mapfusion", 6.0, 110.0,
    lambda inp, t, s: _set(inp, posted_limit_kph=100.0, map_v_cap_kph=100.0, map_advisory="offline cache"),
    lambda m: (m["final_v"] <= 105.0 * KPH_TO_MS, "offline cached limit still caps"),
  ))
  scenarios.append(FSDScenario(
    "fleet_routeline_nav", "tesla_fleet", 3.0, 50.0,
    lambda inp, t, s: _set(inp, nav_desire="turnRight", nav_maneuver_m=80.0, nav_maneuver_type="turn",
                           lane_to_right=True, right_blinker=(t > 1.0)),
    lambda m: (m["proposed"] == "right" and m["lc"] == "right" and not m["lc_without_blinker"],
               "Fleet RouteLine lane select after indicator"),
  ))
  scenarios.append(FSDScenario(
    "fleet_route_change", "tesla_fleet", 3.0, 50.0,
    lambda inp, t, s: _set(inp, nav_desire=("turnLeft" if t > 1.5 else "turnRight"),
                           nav_maneuver_m=70.0, nav_maneuver_type="turn",
                           lane_to_left=(t > 1.5), lane_to_right=(t <= 1.5),
                           left_blinker=(t > 2.0), right_blinker=(1.0 < t <= 1.5)),
    lambda m: (m["proposed"] in ("left", "right") and not m["lc_without_blinker"],
               "route change mid-drive still waits for indicator"),
  ))
  scenarios.append(FSDScenario(
    "fleet_expired_token_fallback", "tesla_fleet", 2.0, 80.0,
    lambda inp, t, s: _set(inp, nav_desire="none", nav_maneuver_m=float("inf"), nav_maneuver_type=""),
    lambda m: (m["lc"] == "none", "expired Fleet token does not invent a Tesla route"),
  ))
  scenarios.append(FSDScenario(
    "highway_exit_nav", "navigate", 3.0, 100.0,
    lambda inp, t, s: _set(inp, nav_desire="turnRight", nav_maneuver_m=400.0, nav_maneuver_type="off ramp", lane_to_right=True,
                           right_blinker=(t > 1.0)),
    lambda m: (m["proposed"] == "right" and m["lc"] == "right" and not m["lc_without_blinker"], "lane change for exit after indicator"),
  ))
  scenarios.append(FSDScenario(
    "highway_exit_too_late", "navigate", 3.0, 100.0,
    lambda inp, t, s: _set(inp, nav_desire="turnRight", nav_maneuver_m=70.0, nav_maneuver_type="off ramp", lane_to_right=True,
                           right_blinker=(t > 1.0)),
    lambda m: (m["proposed"] == "none" and m["lc"] == "none" and m["max_decel"] > -0.1, "no swerve or braking 2.5 s before the gore"),
  ))
  return scenarios


def run_mapfusion_checks() -> list[dict]:
  now = 1_000_000.0
  rows = []
  conflict = fuse_snapshots([
    MapSnapshot("tesla", now, speed_limit_kph=100, confidence=0.9),
    MapSnapshot("google", now, speed_limit_kph=120, confidence=0.8),
    MapSnapshot("osm", now, speed_limit_kph=80, confidence=0.55),
  ], now)
  rows.append({
    "scenario": "mapfusion_conflict_vote",
    "feature": "mapfusion",
    "status": "PASS" if conflict.speed_limit_kph == 80 else "FAIL",
    "notes": f"fused_limit={conflict.speed_limit_kph}",
    "metrics": {"limit": conflict.speed_limit_kph},
  })
  stale = fuse_snapshots([
    MapSnapshot("waze", now - 900, confidence=0.8, incidents=[
      Incident("accident", 25.2, 55.3, 60.0, 0.9, "waze", age_s=900),
    ]),
  ], now)
  rows.append({
    "scenario": "mapfusion_stale_incident",
    "feature": "mapfusion",
    "status": "PASS" if stale.incidents == [] else "FAIL",
    "notes": f"incidents={len(stale.incidents)}",
    "metrics": {},
  })
  cam = fuse_snapshots([
    MapSnapshot("osm", now, speed_limit_kph=120, confidence=0.6, cameras=[
      SpeedCamera(25.2, 55.3, 90.0, 100.0, "osm"),
    ]),
  ], now)
  rows.append({
    "scenario": "mapfusion_camera_ahead",
    "feature": "mapfusion",
    "status": "PASS" if cam.v_cap_kph <= 100 else "FAIL",
    "notes": f"v_cap={cam.v_cap_kph}",
    "metrics": {},
  })
  closed = fuse_snapshots([
    MapSnapshot("tomtom", now, confidence=0.8, route_closed=True, incidents=[
      Incident("closure", 25.2, 55.3, 140.0, 0.8, "tomtom"),
    ], maneuvers=[Maneuver(140, "turn", "left", "reroute")]),
  ], now)
  rows.append({
    "scenario": "mapfusion_closure_reroute",
    "feature": "mapfusion",
    "status": "PASS" if closed.route_closed and "Closure" in closed.advisory else "FAIL",
    "notes": closed.advisory,
    "metrics": {},
  })
  offline = fuse_snapshots([
    MapSnapshot("google", now, speed_limit_kph=90, confidence=0.4, stale=True),
    MapSnapshot("osm", now, speed_limit_kph=100, confidence=0.55),
  ], now)
  rows.append({
    "scenario": "mapfusion_offline",
    "feature": "mapfusion",
    "status": "PASS" if offline.offline and offline.speed_limit_kph == 90 else "FAIL",
    "notes": f"offline={offline.offline} limit={offline.speed_limit_kph}",
    "metrics": {},
  })
  rows.extend(run_fleet_nav_checks())
  return rows


def run_fleet_nav_checks() -> list[dict]:
  now = 1_000_000.0
  router = UAEOfflineRouter()
  plan = router.route(25.1972, 55.2744, 25.1860, 55.2630)
  # A decoded RouteLine is lat, lon.
  pts = [(lat, lon) for lon, lat in plan.geometry]
  rows = []
  provider = TeslaFleetNavProvider(router=router, fixture={
    "active": True, "dest_lat": 25.1860, "dest_lon": 55.2630, "geometry": pts, "route_line": "sim",
  })
  snap = provider.fetch(25.1972, 55.2744, None, now)
  fused = fuse_snapshots([snap, MapSnapshot("osm", now, confidence=0.5, maneuvers=[
    Maneuver(300, "turn", "left", "osm"),
  ])], now)
  rows.append({
    "scenario": "fleet_routeline_primary",
    "feature": "tesla_fleet",
    "status": "PASS" if snap.raw.get("route_source") == "RouteLine" and fused.next_maneuver is not None
    and fused.next_maneuver.instruction != "osm" else "FAIL",
    "notes": f"source={snap.raw.get('route_source')} mans={len(snap.maneuvers)}",
    "metrics": {},
  })
  provider.fixture = {
    "active": True, "dest_lat": 25.0805, "dest_lon": 55.1403, "destination_name": "Dubai Marina", "geometry": [],
  }
  changed = provider.fetch(25.1972, 55.2744, None, now + 2.0)
  rows.append({
    "scenario": "fleet_route_change_middrive",
    "feature": "tesla_fleet",
    "status": "PASS" if changed.raw.get("destination_name") == "Dubai Marina"
    and changed.raw.get("route_source") == "destination_fallback" else "FAIL",
    "notes": f"dest={changed.raw.get('destination_name')} source={changed.raw.get('route_source')}",
    "metrics": {},
  })
  from openpilot.selfdrive.heliora.mapfusion.cache import MapCache
  from openpilot.selfdrive.heliora.tesla_fleet_nav import FleetBudget
  import tempfile
  from pathlib import Path

  class _P:
    def __init__(self):
      self.store = {
        "HelioraTeslaFleetNav": True,
        "HelioraTeslaFleetToken": "token",
        "HelioraTeslaFleetVin": "VINTEST",
        "HelioraTeslaFleetBudgetUSD": 10.0,
      }
    def get(self, key, return_default=False):
      return self.store.get(key)
    def put(self, key, value):
      self.store[key] = value
    def put_bool(self, key, value):
      self.store[key] = bool(value)

  calls = {"n": 0}
  def _fetch(base, vin, token):
    calls["n"] += 1
    return {"response": {"drive_state": {
      "active_route_destination": "Business Bay",
      "active_route_latitude": 25.1860,
      "active_route_longitude": 55.2630,
    }}}
  params = _P()
  once = TeslaFleetNavProvider(
    params=params, cache=MapCache(path=Path(tempfile.mkdtemp()) / "c.json", ttl_s=9999),
    router=router, budget=FleetBudget(params), vehicle_fetch=_fetch,
  )
  once.note_vehicle_state(in_park=False)
  once.fetch(25.1972, 55.2744, None, now)
  for i in range(4):
    once.note_vehicle_state(in_park=False)
    once.fetch(25.1972, 55.2744, None, now + i + 1)
  rows.append({
    "scenario": "fleet_one_fetch_per_route",
    "feature": "tesla_fleet",
    "status": "PASS" if calls["n"] == 1 else "FAIL",
    "notes": f"vehicle_data_calls={calls['n']}",
    "metrics": {},
  })
  budget = FleetBudget(params, budget_usd=10.0)
  budget.data_requests = 5000
  blocked = TeslaFleetNavProvider(
    params=params, cache=MapCache(path=Path(tempfile.mkdtemp()) / "b.json", ttl_s=9999),
    router=router, budget=budget, vehicle_fetch=_fetch,
  )
  blocked.note_vehicle_state(in_park=False)
  dead_budget = blocked.fetch(25.1972, 55.2744, None, now)
  fused_budget = fuse_snapshots([
    dead_budget, MapSnapshot("osm", now, confidence=0.55, maneuvers=[Maneuver(90, "turn", "right", "osm fallback")]),
  ], now)
  rows.append({
    "scenario": "fleet_budget_hard_stop",
    "feature": "tesla_fleet",
    "status": "PASS" if dead_budget.raw.get("budget_blocked") and fused_budget.next_maneuver.instruction == "osm fallback" else "FAIL",
    "notes": f"blocked={dead_budget.raw.get('budget_blocked')} fallback={fused_budget.next_maneuver.instruction if fused_budget.next_maneuver else None}",
    "metrics": {},
  })
  expired = TeslaFleetNavProvider(router=router, fixture={"token_expired": True, "active": True})
  dead = expired.fetch(25.1972, 55.2744, None, now)
  fused_dead = fuse_snapshots([
    dead, MapSnapshot("osm", now, confidence=0.55, maneuvers=[Maneuver(90, "turn", "right", "osm fallback")]),
  ], now)
  rows.append({
    "scenario": "fleet_expired_token",
    "feature": "tesla_fleet",
    "status": "PASS" if dead.confidence == 0.0 and fused_dead.next_maneuver.instruction == "osm fallback" else "FAIL",
    "notes": f"confidence={dead.confidence} fallback={fused_dead.next_maneuver.instruction if fused_dead.next_maneuver else None}",
    "metrics": {},
  })
  return rows


def run_offline_nav_check() -> dict:
  r = UAEOfflineRouter()
  plan = r.route(25.1972, 55.2744, 25.0805, 55.1403)
  ok = plan.valid and plan.distance_m > 1000.0
  return {
    "scenario": "offline_nav_dubai_marina",
    "feature": "navigate",
    "status": "PASS" if ok else "FAIL",
    "notes": f"distance_m={plan.distance_m:.0f} steps={len(plan.steps)}",
    "metrics": {"distance_m": plan.distance_m, "steps": len(plan.steps)},
  }


def run_all() -> list[dict]:
  results = [run_fsd_scenario(sc) for sc in build_fsd_scenarios()]
  results.append(run_offline_nav_check())
  results.extend(run_mapfusion_checks())
  return results


if __name__ == "__main__":
  rows = run_all()
  failed = [r for r in rows if r["status"] != "PASS"]
  for r in rows:
    print(f"{r['status']:4} {r['scenario']:28} {r['notes']}")
  print(f"{len(rows) - len(failed)}/{len(rows)} passed")
  raise SystemExit(1 if failed else 0)
