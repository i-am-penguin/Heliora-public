"""FSDRuntime glue: every message field and param that feeds the planner, with real cereal messages."""
import math
import random
from types import SimpleNamespace

import pytest

import openpilot.cereal.messaging as messaging
from openpilot.cereal import log
from openpilot.selfdrive.controls.lib.desire_helper import DesireHelper
from openpilot.selfdrive.controls.lib.road_obstacles import RoadObstacles
from openpilot.selfdrive.heliora import fsd_runtime
from openpilot.selfdrive.heliora.fsd_parity import FSDInputs, FSDOutputs, FSDPlanner, TESLA_ACCEL_MAX, TESLA_ACCEL_MIN, TL_RED
from openpilot.selfdrive.controls.radard import RADAR_TO_CAMERA
from openpilot.selfdrive.heliora.fsd_runtime import FSDRuntime, apply_longitudinal
from openpilot.selfdrive.heliora.mapfusion.schema import FusedMap, Maneuver
from tools.heliora_sim.replay_fsd import SERVICES, MemoryParams, ReplaySM


class LiveSM(ReplaySM):
  """All services alive, and set() edits a message field by its dotted path."""

  def __init__(self, dead=("navInstruction", "gpsLocation", "gpsLocationExternal", "helioraMultiCamState"), **car):
    super().__init__()
    self.msgs = {s: messaging.new_message(s) for s in SERVICES}
    self.data = {s: getattr(m, s) for s, m in self.msgs.items()}
    self.seen = {s: s not in dead for s in SERVICES}
    cs = self.data["carState"]
    cs.vEgo, cs.gearShifter, cs.vCruise = 25.0, "drive", 110.0
    for k, v in car.items():
      setattr(cs, k, v)

  def set(self, path, value):
    service, *parts = path.split(".")
    obj = self.data[service]
    for part in parts[:-1]:
      obj = getattr(obj, part)
    setattr(obj, parts[-1], value)
    self.seen[service] = True
    return self


def clear_sides(sm, state=6):
  """Tesla's blind spot warnings arrive, and report nobody."""
  return sm.set("helioraMultiCamState.canVisionActive", True).set("helioraMultiCamState.autoLaneChangeState", state)


def inputs(sm, **params):
  return FSDRuntime(MemoryParams(params)).build_inputs(sm)


@pytest.mark.parametrize("field, value, name", [
  ("standstill", True, "standstill"), ("gasPressed", True, "gas_pressed"), ("brakePressed", True, "brake_pressed"),
  ("leftBlinker", True, "left_blinker"), ("rightBlinker", True, "right_blinker"),
  ("leftBlindspot", True, "left_blindspot"), ("rightBlindspot", True, "right_blindspot"),
])
def test_car_state(field, value, name):
  assert getattr(inputs(LiveSM()), name) is False
  inp = inputs(LiveSM(**{field: value}))
  assert getattr(inp, name) is True
  assert inp.v_ego == 25.0 and inp.v_cruise == pytest.approx(110.0 / 3.6)


@pytest.mark.parametrize("gear, park, drive", [("drive", False, True), ("park", True, False), ("reverse", False, False), ("neutral", False, False)])
def test_gear(gear, park, drive):
  inp = inputs(LiveSM(gearShifter=gear))
  assert (inp.in_park, inp.gear_drive) == (park, drive)


@pytest.mark.parametrize("key, name", [
  ("HelioraWipersActive", "wipers_active"), ("HelioraDASFcw", "das_fcw"), ("HelioraDASSideLeft", "das_side_left"),
  ("HelioraDASSideRight", "das_side_right"), ("HelioraDASCrossLeft", "das_cross_left"), ("HelioraDASCrossRight", "das_cross_right"),
  ("HelioraStalkLeft", "stalk_left"), ("HelioraStalkRight", "stalk_right"),
])
def test_tesla_flags(key, name):
  assert getattr(inputs(LiveSM()), name) is False
  assert getattr(inputs(LiveSM(), **{key: True}), name) is True


def test_traffic_light_and_stop_line():
  params = MemoryParams({"HelioraDASTrafficLight": TL_RED, "HelioraDASStopLineM": 42.5})
  runtime = FSDRuntime(params)
  inp = runtime.build_inputs(LiveSM())
  assert (inp.traffic_light, inp.stop_line_m) == (TL_RED, math.inf), "the car has not driven towards it yet"
  for i in range(6):  # 25 m/s
    params.put("HelioraDASStopLineM", 42.5 - 1.25 * (i + 1))
    inp = runtime.build_inputs(LiveSM())
  assert inp.stop_line_m == pytest.approx(35.0)
  assert math.isinf(inputs(LiveSM(), HelioraDASStopLineM=0.0).stop_line_m), "0 means no line, not a line at the bumper"


@pytest.mark.parametrize("fused, can, expected", [(80, 100, 80.0), (0, 100, 100.0), (0, 0, 0.0), (None, None, 0.0), ("junk", 60, 60.0)])
def test_posted_limit_prefers_the_fused_value(fused, can, expected):
  assert inputs(LiveSM(), HelioraUAEFusedLimitKph=fused, HelioraUAESpeedLimitKph=can).posted_limit_kph == expected


def test_leads():
  sm = LiveSM().set("radarState.leadOne.present", True).set("radarState.leadOne.dRel", 40.0).set("radarState.leadOne.vLead", 20.0)
  sm.set("radarState.leadTwo.present", True).set("radarState.leadTwo.dRel", 60.0).set("radarState.leadTwo.vLead", 0.2)
  inp = inputs(sm)
  assert (inp.lead_present, inp.lead_d_rel, inp.lead_v, inp.slower_lead, inp.lead_stationary) == (True, 40.0, 20.0, True, False)
  assert (inp.lead_two_present, inp.lead_two_d_rel) == (True, 60.0)
  assert not inputs(sm.set("radarState.leadOne.vLead", 24.0)).slower_lead
  assert inputs(sm.set("radarState.leadOne.vLead", 0.0)).lead_stationary


def test_lane_lines():
  for probs, left, right in (([0.9] * 4, True, True), ([0.2, 0.9, 0.9, 0.9], False, True), ([0.9, 0.9, 0.9, 0.2], True, False)):
    sm = LiveSM().set("modelV2.laneLines", [{"y": [y]} for y in (-5.4, -1.8, 1.8, 5.4)]).set("modelV2.laneLineProbs", probs)
    inp = inputs(sm)
    assert (inp.lane_to_left, inp.lane_to_right) == (left, right)


def test_model_stop_without_a_lead_counts_as_a_person_only_in_town():
  for v, lead, person in ((10.0, False, True), (10.0, True, False), (20.0, False, False)):
    sm = LiveSM(vEgo=v).set("modelV2.action.shouldStop", True).set("radarState.leadOne.present", lead)
    assert inputs(sm).pedestrian_in_path is person


@pytest.mark.parametrize("side", ["left", "right"])
def test_side_cameras_block_a_change(side):
  other = "right" if side == "left" else "left"
  inp = inputs(LiveSM().set(f"helioraMultiCamState.{side}LaneChangeBlocked", True))
  assert (getattr(inp, f"{side}_blindspot"), getattr(inp, f"{other}_blindspot")) == (True, False)
  for scale, threat in ((0.7, True), (0.5, False)):
    inp = inputs(LiveSM().set(f"helioraMultiCamState.{side}ThreatScale", scale))
    assert getattr(inp, f"side_cam_{side}_threat") is threat


def test_unresponsive_driver_reaches_the_planner():
  sm = LiveSM().set("driverMonitoringState.noResponseForceDecel", True)
  assert inputs(sm).dm_no_response
  assert FSDRuntime(MemoryParams()).update(sm).a_target < 0.0


@pytest.mark.parametrize("left, right, desire", [(True, False, "turnLeft"), (False, True, "turnRight"), (True, True, "none"), (False, False, "none")])
def test_tesla_navigation(left, right, desire):
  on = {"HelioraTeslaNav": True, "HelioraTeslaNavSeen": True, "HelioraTeslaNavActive": True, "HelioraTeslaNextBranchM": 350.0,
        "HelioraTeslaNextLeft": left, "HelioraTeslaNextRight": right, "HelioraTeslaMapSpeedKph": 80}
  inp = inputs(LiveSM(), **on)
  assert (inp.nav_desire, inp.nav_maneuver_m, inp.posted_limit_kph) == (desire, 350.0, 80.0)
  for off in ("HelioraTeslaNav", "HelioraTeslaNavSeen"):
    inp = inputs(LiveSM(), **(on | {off: False}))
    assert (inp.nav_desire, inp.posted_limit_kph) == ("none", 0.0)


def test_lower_of_two_limits_wins():
  on = {"HelioraTeslaNav": True, "HelioraTeslaNavSeen": True, "HelioraTeslaNavActive": True}
  assert inputs(LiveSM(), **on, HelioraTeslaMapSpeedKph=80, HelioraUAEFusedLimitKph=60).posted_limit_kph == 60.0
  assert inputs(LiveSM(), **on, HelioraTeslaMapSpeedKph=60, HelioraUAEFusedLimitKph=80).posted_limit_kph == 60.0


def fused(**kw):
  return FusedMap(position=(24.5, 54.5), **kw)


def with_fusion(value, **params):
  store = MemoryParams({"HelioraMapFusion": True} | params)
  rt = FSDRuntime(store)
  rt._fused, rt._fusion_busy = value, True  # as if the background thread had delivered it
  sm = LiveSM().set("gpsLocation.latitude", 24.5).set("gpsLocation.longitude", 54.5)
  return rt.build_inputs(sm), store


def test_map_fusion_limits_and_warnings():
  near, far = SimpleNamespace(distance_m=200.0, kind="crash"), SimpleNamespace(distance_m=900.0, kind="jam")
  inp, store = with_fusion(fused(speed_limit_kph=80.0, cameras=[far, near], incidents=[far, near], advisory="Crash ahead"))
  assert (inp.posted_limit_kph, inp.map_camera_ahead, inp.map_incident, inp.map_advisory) == (80.0, True, "crash", "Crash ahead")
  assert (store.get("HelioraMapFusionLimitKph"), store.get("HelioraMapFusionAdvisory")) == (80, "Crash ahead")
  inp, _ = with_fusion(fused(speed_limit_kph=120.0, cameras=[far], incidents=[far]), HelioraUAEFusedLimitKph=100)
  assert (inp.posted_limit_kph, inp.map_camera_ahead, inp.map_incident) == (100.0, False, "")


def test_map_fusion_fills_in_the_route_only_when_there_is_none():
  step = Maneuver(maneuver_type="off ramp", modifier="right", distance_m=300.0)
  inp, _ = with_fusion(fused(next_maneuver=step))
  assert (inp.nav_desire, inp.nav_maneuver_m, inp.nav_maneuver_type) == ("turnRight", 300.0, "off ramp")


@pytest.mark.parametrize("cap, limit, own, expected", [
  (60.0, 0.0, 0, 60.0), (60.0, 80.0, 0, 60.0), (60.0, 80.0, 100, 60.0), (60.0, 80.0, 40, 40.0), (0.0, 80.0, 100, 80.0), (0.0, 0.0, 100, 100.0),
])
def test_map_speed_cap_and_limit(cap, limit, own, expected):
  inp, _ = with_fusion(fused(v_cap_kph=cap, speed_limit_kph=limit), HelioraUAEFusedLimitKph=own)
  assert (inp.posted_limit_kph, inp.map_v_cap_kph) == (expected, cap)


@pytest.mark.parametrize("distance, camera, incident", [(240.0, True, True), (260.0, False, True), (310.0, False, False)])
def test_map_warning_distances(distance, camera, incident):
  thing = SimpleNamespace(distance_m=distance, kind="crash")
  inp, _ = with_fusion(fused(cameras=[thing], incidents=[thing]))
  assert (inp.map_camera_ahead, bool(inp.map_incident)) == (camera, incident)


def test_map_lane_hint_yields_to_a_real_route():
  step = Maneuver(maneuver_type="fork", modifier="left", distance_m=150.0)
  inp, _ = with_fusion(fused(lane_desire="keepLeft", next_maneuver=step))
  assert (inp.map_lane_desire, inp.nav_maneuver_m) == ("keepLeft", 150.0)
  tesla = {"HelioraTeslaNav": True, "HelioraTeslaNavSeen": True, "HelioraTeslaNavActive": True, "HelioraTeslaNextRight": True, "HelioraTeslaNextBranchM": 500.0}
  inp, _ = with_fusion(fused(lane_desire="keepLeft", next_maneuver=step), **tesla)
  assert (inp.map_lane_desire, inp.nav_desire, inp.nav_maneuver_m) == ("none", "turnRight", 500.0)


def test_map_fusion_off_or_without_gps_is_ignored():
  store = MemoryParams({"HelioraMapFusion": True})
  rt = FSDRuntime(store)
  rt._fused, rt._fusion_busy = fused(speed_limit_kph=60.0), True
  assert rt.build_inputs(LiveSM()).posted_limit_kph == 0.0
  sm = LiveSM().set("gpsLocation.latitude", 24.5).set("gpsLocation.longitude", 54.5)
  assert rt.build_inputs(sm).posted_limit_kph == 60.0
  store.values["HelioraMapFusion"] = False
  rt.refresh_params()
  assert rt.build_inputs(sm).posted_limit_kph == 0.0


@pytest.mark.parametrize("params, expected", [
  ({"NavDestination": {"latitude": 25.1, "longitude": 55.1}, "HelioraWazeDeepLink": "https://waze.com/ul?ll=24.4,54.4"}, (25.1, 55.1)),
  ({"HelioraWazeDeepLink": b"https://waze.com/ul?ll=24.4,54.4&navigate=yes", "HelioraTeslaFleetDestLat": 25.3, "HelioraTeslaFleetDestLon": 55.3}, (24.4, 54.4)),
  ({"HelioraTeslaFleetDestLat": 25.3, "HelioraTeslaFleetDestLon": 55.3}, (25.3, 55.3)),
  ({"HelioraTeslaFleetDestLat": 25.3}, None),
  ({}, None),
])
def test_destination_source_and_refresh_rate(monkeypatch, params, expected):
  """The map refresh runs in a thread. Here it runs at once, so that its arguments and its rate can be checked."""
  clock, calls = [1000.0], []

  class Now:
    def __init__(self, target, daemon, args=()):
      self.go = lambda: target(*args)

    def start(self):
      self.go()

  monkeypatch.setattr(fsd_runtime, "threading", SimpleNamespace(Thread=Now))
  monkeypatch.setattr(fsd_runtime, "time", SimpleNamespace(monotonic=lambda: clock[0]))
  rt = FSDRuntime(MemoryParams({"HelioraMapFusion": True} | params))
  assert rt._fusion is not None
  monkeypatch.setattr(rt._fusion, "update", lambda *a: calls.append(a) or fused())
  sm = LiveSM().set("gpsLocation.latitude", 24.5).set("gpsLocation.longitude", 54.5)
  for _ in range(24):  # 12 s
    rt.build_inputs(sm)
    clock[0] += 0.5
  assert len(calls) == 3
  assert {c[2] for c in calls} == {expected}


@pytest.mark.parametrize("text, name", [
  ("STOP", "stop_sign"), ("Give way", "give_way"), ("yield ahead", "give_way"), ("School bus", "school_bus"), ("fog", "fog"),
  ("Emergency vehicle", "emergency_vehicle"), ("Hazard ahead", "hazards_ahead"),
])
def test_sign_advisories(text, name):
  flags = ("stop_sign", "give_way", "school_bus", "fog", "emergency_vehicle", "hazards_ahead")
  for value in (text, text.encode()):
    inp = inputs(LiveSM(), HelioraUAEActiveAdvisory=value)
    assert [f for f in flags if getattr(inp, f)] == [name]


def test_school_sign_needs_its_switch():
  assert inputs(LiveSM(), HelioraUAESchoolZoneControl=True, HelioraUAEFusedLimitKph=30).school_zone
  assert not inputs(LiveSM(), HelioraUAESchoolZoneControl=False, HelioraUAEFusedLimitKph=30).school_zone
  assert not inputs(LiveSM(), HelioraUAESchoolZoneControl=True, HelioraUAEFusedLimitKph=80).school_zone


def route(mtype, modifier, distance):
  return inputs(LiveSM().set("navInstruction.maneuverType", mtype).set("navInstruction.maneuverModifier", modifier)
                .set("navInstruction.maneuverDistance", distance))


def test_route_flags():
  near = route("turn", "left", 40.0)
  assert (near.nav_desire, near.nav_maneuver_m, near.nav_maneuver_type) == ("turnLeft", 40.0, "turn")
  assert near.unprotected_turn and not near.merge and not near.u_turn
  assert not route("turn", "left", 60.0).unprotected_turn
  assert route("merge", "slight left", 200.0).merge
  assert route("on ramp", "right", 200.0).merge
  assert route("uturn", "left", 200.0).u_turn


@pytest.mark.parametrize("edges, expected", [([-3.0, 4.0], (3.0, 4.0)), ([None, 4.0], None), ([-3.0, None], None)])
def test_road_edges(edges, expected):
  sm = LiveSM().set("modelV2.roadEdges", [{"y": [] if y is None else [y]} for y in edges])
  inp, default = inputs(sm), inputs(LiveSM())
  assert (inp.left_road_edge_m, inp.right_road_edge_m) == (expected or (default.left_road_edge_m, default.right_road_edge_m))


@pytest.mark.parametrize("kind, side, way, free", [("cone", 0.0, True, (True, True)), ("debris", 0.0, True, (True, True)),
                                                   ("cone", 3.5, False, (False, True)), ("cone", -3.5, False, (True, False))])
def test_cones_and_debris(kind, side, way, free):
  rt = FSDRuntime(MemoryParams({}))
  rt.road_obstacles = RoadObstacles()
  for look in range(2):
    track = SimpleNamespace(**{"class": kind}, trackId=look, dRel=40.0 - 25.0 * 0.5 * look, yRel=side, prob=0.8, dRelStd=1.0, yRelStd=0.1)
    for _ in range(10):
      rt.road_obstacles.update(SimpleNamespace(available=True, frameAgeMs=0.0, tracks=[track]), 25.0)
  sm = LiveSM().set("modelV2.laneLineProbs", [0.9] * 4)
  sm.set("modelV2.laneLines", [{"y": [y]} for y in (-5.4, -1.8, 1.8, 5.4)])
  sm.set("modelV2.roadEdges", [{"y": [-7.0]}, {"y": [7.0]}])
  inp = rt.build_inputs(sm)
  assert (inp.cone_in_path, inp.debris_in_path) == (way and kind == "cone", way and kind == "debris")
  assert (inp.lane_to_left, inp.lane_to_right) == free


def test_a_failing_map_provider_is_contained(monkeypatch):
  rt = FSDRuntime(MemoryParams({"HelioraMapFusion": True}))

  def broken(*_):
    raise OSError("no network")
  assert rt._fusion is not None
  monkeypatch.setattr(rt._fusion, "update", broken)
  rt._fusion_busy = True
  rt._refresh_fusion(24.5, 54.5, None)
  assert (rt._fused, rt._fusion_busy) == (None, False)


@pytest.mark.parametrize("car, nav, turn", [
  ({"leftBlinker": True}, None, "left"), ({"rightBlinker": True}, ("turn", "left", 20.0), "right"), ({"leftBlinker": True, "rightBlinker": True}, None, ""),
  ({}, ("turn", "left", 20.0), "left"), ({}, ("turn", "left", 200.0), ""), ({}, ("off ramp", "right", 20.0), ""),
])
def test_which_way_we_turn(car, nav, turn):
  sm = LiveSM(**car)
  if nav is not None:
    for field, value in zip(("maneuverType", "maneuverModifier", "maneuverDistance"), nav, strict=True):
      sm.set(f"navInstruction.{field}", value)
  rt = FSDRuntime(MemoryParams())
  rt.update(sm)
  assert rt.junction(sm) == (turn, False)


def test_the_planners_notice_is_shown_without_the_fsd_option():
  store = MemoryParams({"HelioraFSD": False})
  rt = FSDRuntime(store)
  for notice in ("Waiting for crossing traffic", ""):
    rt.notice = notice
    rt.update(LiveSM())
    assert store.get("HelioraFSDAdvisory") == notice


@pytest.mark.parametrize("known, sm", [
  (True, clear_sides(LiveSM())), (False, LiveSM()), (False, LiveSM().set("helioraMultiCamState.canVisionActive", False)),
])
def test_no_signal_means_nobody_knows(known, sm):
  inp = inputs(sm)
  assert (inp.left_known, inp.right_known, inp.tesla_lane_left) == (known, known, known)


def test_an_old_or_unavailable_signal_is_not_known_either():
  sm = clear_sides(LiveSM())
  sm.logMonoTime["modelV2"] = int(0.6e9)
  assert not inputs(sm).left_known
  inp = inputs(clear_sides(LiveSM()).set("helioraMultiCamState.leftBlindspotLevel", 3))
  assert (inp.left_known, inp.right_known) == (False, True)


@pytest.mark.parametrize("state, offer", [(6, "left"), (8, "left"), (7, "none"), (1, "none"), (0, "none")])
def test_tesla_can_only_speak_against_an_offer(state, offer):
  def slow_lead(sm):
    sm.set("radarState.leadOne.present", True).set("radarState.leadOne.dRel", 70.0).set("radarState.leadOne.vLead", 18.0)
    return sm.set("modelV2.laneLines", [{"y": [y]} for y in (-5.4, -1.8, 1.8, 5.4)]).set("modelV2.laneLineProbs", [0.9] * 4)
  assert FSDRuntime(MemoryParams()).update(slow_lead(clear_sides(LiveSM(), state))).proposed_lane_change == offer
  busy = slow_lead(clear_sides(LiveSM(leftBlindspot=True), state))
  assert FSDRuntime(MemoryParams()).update(busy).proposed_lane_change == "none", "the blind spot warning always wins"


def road(**extra):
  """Our lane and one on each side, seen up to 200 m ahead."""
  x = [5.0 * i for i in range(41)]
  sm = clear_sides(LiveSM(**extra)).set("modelV2.laneLines", [{"x": x, "y": [y] * 41} for y in (-5.4, -1.8, 1.8, 5.4)])
  return sm.set("modelV2.laneLineProbs", [0.9] * 4)


def test_the_indicator_holds_while_nobody_knows():
  for known, value in ((True, "none"), (False, "hold")):
    store = MemoryParams()
    sm = road(leftBlinker=True).set("helioraMultiCamState.canVisionActive", known)
    FSDRuntime(store).update(sm)
    assert store.get("HelioraFSDAutoLaneChangeDir") == value


def test_cars_ahead_in_the_next_lane_come_from_the_detector():
  rt = FSDRuntime(MemoryParams())
  sm = road().set("helioraObjectTracks.available", True)
  sm.set("helioraObjectTracks.tracks", [{"class": "vehicle", "dRel": 40.0, "yRel": 3.6, "vLead": 20.0}, {"class": "vehicle", "dRel": 20.0, "yRel": 0.0}])
  for _ in range(10):
    inp = rt.build_inputs(sm)
  assert inp.front_measured and inp.front_right is None
  assert inp.front_left is not None and inp.front_left.gap == pytest.approx(40.0 - RADAR_TO_CAMERA, abs=3.0)
  sm.logMonoTime["modelV2"] = int(0.6e9)
  assert not rt.build_inputs(sm).front_measured


def test_an_ending_lane_asks_for_the_one_beside_it():
  rt, sm = FSDRuntime(MemoryParams()), road()
  x = [5.0 * i for i in range(41)]
  sm.set("modelV2.laneLines", [{"x": x, "y": y} for y in ([-5.4] * 41, [-1.8] * 41, [1.8 - 0.05 * max(0.0, d - 60.0) for d in x], [5.4] * 41)])
  offers = []
  for i in range(40):
    if i:
      sm.set("modelV2.laneLines", [{"x": x, "y": y} for y in (
        [-5.4] * 41, [-1.8] * 41, [1.8 - 0.05 * max(0.0, d + 1.25 * i - 60.0) for d in x], [5.4] * 41)])
    offers.append(rt.update(sm).proposed_lane_change)
  assert offers[5] == "none" and offers[-1] == "left"


def test_outputs_are_published():
  store = MemoryParams()
  sm = clear_sides(LiveSM()).set("radarState.leadOne.present", True).set("radarState.leadOne.dRel", 70.0).set("radarState.leadOne.vLead", 18.0)
  sm.set("modelV2.laneLines", [{"y": [y]} for y in (-5.4, -1.8, 1.8, 5.4)]).set("modelV2.laneLineProbs", [0.9] * 4)
  FSDRuntime(store).update(sm)
  assert store.get("HelioraFSDAutoLaneChangeDir") == store.get("HelioraFSDLaneChangeProposal") == "left"
  assert "tap left indicator" in store.get("HelioraFSDAdvisory")
  assert store.get("HelioraFSDLaneChangeChimeNow") is True


@pytest.mark.parametrize("out, value", [
  (FSDOutputs(), "none"), (FSDOutputs(indicator_is_for_route=True), "hold"), (FSDOutputs(indicator_is_for_route=True, proposed_lane_change="left"), "left"),
])
def test_an_indicator_for_the_route_is_not_for_a_lane_change(monkeypatch, out, value):
  store = MemoryParams()
  rt = FSDRuntime(store)
  monkeypatch.setattr(rt.planner, "update", lambda inp: out)
  rt.update(LiveSM())
  assert store.get("HelioraFSDAutoLaneChangeDir") == value


def test_where_an_indicator_is_for_the_route():
  assert not FSDPlanner().update(FSDInputs(v_ego=15.0, lat_active=True)).indicator_is_for_route
  for place in ("roundabout", "toll_gantry", "no_lane_change_zone"):
    inp = FSDInputs(v_ego=15.0, lat_active=True)
    setattr(inp, place, True)
    assert FSDPlanner().update(inp).indicator_is_for_route, place


@pytest.mark.parametrize("params", [None, "raises"])
def test_missing_or_broken_params_mean_off(params):
  def fail(*_, **__):
    raise RuntimeError("params unavailable")
  rt = FSDRuntime(None if params is None else SimpleNamespace(get=fail, put=fail, put_bool=fail))
  assert rt.enabled is False
  out = rt.update(LiveSM())
  assert (out.proposed_lane_change, out.desire, out.should_stop) == ("none", "none", False)


WEIRD = [0.0, -5.0, 1e9, math.nan, math.inf, -math.inf]


def fuzz(seed):
  """
  15 s of nonsense per seed: random and broken sensor values, services dropping out, params changing underneath.
  Whatever comes in, the request stays inside the limits and no lane change starts without its indicator.
  """
  rng = random.Random(seed)
  number = lambda lo, hi: rng.choice(WEIRD) if rng.random() < 0.02 else rng.uniform(lo, hi)  # noqa: E731
  store, helper = MemoryParams(), DesireHelper()
  rt = FSDRuntime(store)
  starting = log.LaneChangeState.laneChangeStarting
  car: dict[str, bool] = {}
  overtaking = False
  changes = brakes = 0
  for frame in range(300):
    if frame % 20 == 0:
      car = {k: rng.random() < 0.3 for k in ("leftBlinker", "rightBlinker", "leftBlindspot", "rightBlindspot", "gasPressed", "brakePressed", "standstill")}
      overtaking = rng.random() < 0.5  # a clean road with a slow lead, where offers do come up
      if overtaking:
        car |= {"leftBlinker": rng.random() < 0.7, "rightBlinker": rng.random() < 0.1}
      store.values |= {
        "HelioraDASTrafficLight": rng.randint(0, 5), "HelioraDASStopLineM": number(0.0, 120.0), "HelioraDASFcw": rng.random() < 0.05,
        "HelioraUAEFusedLimitKph": rng.choice([0, 30, 60, 120, -1, None]), "HelioraTeslaNav": rng.random() < 0.5, "HelioraTeslaNavSeen": True,
        "HelioraTeslaNavActive": True, "HelioraTeslaNextBranchM": number(0.0, 900.0), "HelioraTeslaNextRight": rng.random() < 0.5,
      }
    sm = LiveSM(vEgo=number(25.0, 30.0) if overtaking else number(0.0, 40.0), aEgo=number(-3.0, 2.0), **car)
    for path, value in (
      ("radarState.leadOne.present", rng.random() < 0.6), ("radarState.leadOne.dRel", number(2.0, 150.0)), ("radarState.leadOne.vLead", number(0.0, 40.0)),
      ("modelV2.action.shouldStop", rng.random() < 0.05), ("modelV2.laneLineProbs", [min(1.0, max(0.0, rng.random())) for _ in range(rng.choice([0, 4]))]),
      ("modelV2.laneLines", [{"y": [number(-6.0, 6.0)]} if rng.random() < 0.9 else {"y": []} for _ in range(rng.choice([0, 4]))]),
      ("navInstruction.maneuverType", rng.choice(["", "turn", "off ramp", "roundabout", "fork", "???"])),
      ("navInstruction.maneuverModifier", rng.choice(["", "left", "right", "uturn", "???"])), ("navInstruction.maneuverDistance", number(0.0, 3000.0)),
      ("gpsLocation.latitude", number(22.0, 26.0)), ("gpsLocation.longitude", number(51.0, 56.0)),
    ):
      sm.set(path, value)
    if overtaking and rng.random() < 0.9:
      sm.set("radarState.leadOne.present", True).set("radarState.leadOne.dRel", 70.0).set("radarState.leadOne.vLead", 18.0)
      sm.set("modelV2.laneLines", [{"y": [y]} for y in (-5.4, -1.8, 1.8, 5.4)]).set("modelV2.laneLineProbs", [0.9] * 4)
    if rng.random() < 0.9:
      clear_sides(sm)
    for s in SERVICES:
      sm.seen[s] = sm.seen[s] and rng.random() > 0.1
    out = rt.update(sm)
    a_stock = rng.uniform(TESLA_ACCEL_MIN, TESLA_ACCEL_MAX)
    accel, _ = apply_longitudinal(a_stock, False, out)
    assert math.isfinite(accel) and TESLA_ACCEL_MIN <= accel <= a_stock
    brakes += accel < a_stock
    was = helper.lane_change_state
    helper.update(sm["carState"], True, rng.random(), auto_lane_change_dir=out.proposed_lane_change, nav_desire=out.desire)
    if helper.lane_change_state == starting and was != starting:
      side = "left" if helper.desire == log.Desire.laneChangeLeft else "right"
      assert car[f"{side}Blinker"] and not car[f"{side}Blindspot"]
      assert car["leftBlinker"] != car["rightBlinker"]
      changes += 1
  return changes, brakes


def test_fuzz():
  results = [fuzz(seed) for seed in range(20)]
  assert sum(c for c, _ in results) >= 10, "the fuzz must reach lane changes to mean anything"
  assert all(b > 0 for _, b in results)
