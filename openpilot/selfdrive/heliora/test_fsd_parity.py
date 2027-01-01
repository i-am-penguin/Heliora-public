"""Unit tests for Heliora FSD-parity overlays and offline UAE routing."""
from __future__ import annotations

import itertools
import math
import threading
import unittest
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

from openpilot.selfdrive.heliora.fsd_parity import (
  FSDInputs,
  FSDPlanner,
  IMPOSSIBLE_THROUGH_COMMA,
  KPH_TO_MS,
  SpeedProfile,
  TESLA_ACCEL_MAX,
  TESLA_ACCEL_MIN,
  TL_GREEN,
  TL_RED,
  TL_YELLOW,
  auto_max_speed_kph,
  clip_accel,
  decode_stop_line_m,
  decode_traffic_light,
  light_stop_accel,
  desire_to_nav,
  profile_follow_s,
  stopping_accel,
  weather_speed_cap_kph,
)
from openpilot.selfdrive.heliora.fsd_runtime import FSDRuntime
from openpilot.selfdrive.heliora.offline_nav import UAEOfflineRouter, mapbox_steps_to_desire
from openpilot.selfdrive.heliora.uae_osm import haversine_m


class TestSafetyClamps(unittest.TestCase):
  def test_clip_accel_tesla_limits(self):
    self.assertEqual(clip_accel(-9.0), TESLA_ACCEL_MIN)
    self.assertEqual(clip_accel(9.0), TESLA_ACCEL_MAX)
    self.assertEqual(clip_accel(float("nan")), 0.0)

  def test_stopping_accel_never_below_panda(self):
    a = stopping_accel(30.0, 8.0)
    self.assertGreaterEqual(a, TESLA_ACCEL_MIN)
    self.assertLessEqual(a, 0.0)


class TestTrafficLights(unittest.TestCase):
  def test_decode(self):
    self.assertEqual(decode_traffic_light(1), TL_RED)
    self.assertEqual(decode_traffic_light("2"), TL_GREEN)
    self.assertEqual(decode_traffic_light(99), 0)
    self.assertTrue(math.isinf(decode_stop_line_m(255.0)))
    self.assertEqual(decode_stop_line_m(20.0), 20.0)

  def test_red_light_waits_until_braking_is_needed(self):
    """The driving model leads. The overlay joins in only when the line comes too close, and never lets go before the line."""
    self.assertIsNone(light_stop_accel(15.0, 120.0, False))
    self.assertLess(light_stop_accel(15.0, 60.0, False) or 0.0, -1.0)
    self.assertIsNone(light_stop_accel(3.0, 40.0, True), "slowed too early: roll on to the line")
    for v in (5.0, 10.0, 15.0, 20.0):
      stop_m, speed, braking, hardest = 95.0, v, False, 0.0
      while speed > 0.25 and stop_m > 0.0:
        a = light_stop_accel(speed, stop_m, braking)
        braking = a is not None
        hardest = min(hardest, a or 0.0)
        speed = max(0.0, speed + (a or 0.0) * 0.05)
        stop_m -= speed * 0.05
      self.assertGreater(stop_m, 0.5, f"over the line from {v} m/s")
      self.assertGreater(hardest, -2.7)

  def test_red_light_behind_the_car_is_over(self):
    self.assertIsNone(light_stop_accel(5.0, 1.5, False))
    self.assertLess(light_stop_accel(2.8, 1.5, True) or 0.0, -0.9, "still braking for this line")
    self.assertEqual(light_stop_accel(0.0, 3.0, True), 0.0)

  def test_stock_plan_keeps_its_own_leads(self):
    """Next to the stock planner, following a lead twice braked twice. Hazards still count."""
    lead: dict[str, Any] = {"v_ego": 20.0, "lead_present": True, "lead_d_rel": 15.0, "lead_v": 10.0, "long_active": True}
    self.assertIn("follow_gap", FSDPlanner().update(FSDInputs(**lead)).reasons)
    out = FSDPlanner().update(FSDInputs(**lead, stock_plan=True))
    self.assertNotIn("follow_gap", out.reasons)
    red = FSDPlanner().update(FSDInputs(**lead, stock_plan=True, traffic_light=TL_RED, stop_line_m=30.0))
    self.assertIn("traffic_light_stop", red.reasons)

  def test_red_light_stops(self):
    p = FSDPlanner()
    out = None
    for _ in range(24):
      out = p.update(FSDInputs(v_ego=15.0, traffic_light=TL_RED, stop_line_m=25.0, long_active=True))
    self.assertIsNotNone(out)
    self.assertLess(out.a_target, -0.5)
    self.assertIn("traffic_light_stop", out.reasons)

  def test_creep_toward_stop_line(self):
    p = FSDPlanner()
    out = p.update(FSDInputs(v_ego=0.8, traffic_light=TL_RED, stop_line_m=8.0, long_active=True))
    self.assertTrue(out.creep)
    hold = None
    for _ in range(16):
      hold = p.update(FSDInputs(v_ego=0.3, traffic_light=TL_RED, stop_line_m=4.0, long_active=True, standstill=True))
    self.assertTrue(hold.should_stop)

  def test_green_chime_after_hold(self):
    p = FSDPlanner()
    p.update(FSDInputs(v_ego=0.0, standstill=True, traffic_light=TL_RED, stop_line_m=4.0))
    out = p.update(FSDInputs(v_ego=0.0, standstill=True, traffic_light=TL_GREEN, stop_line_m=4.0))
    self.assertTrue(out.green_chime)

  def test_yellow_close_proceeds(self):
    p = FSDPlanner()
    # Conservative yellow: 16 m/s at 8 m cannot stop without exceeding the Tesla floor,
    # so this committed case may proceed. A farther yellow must stop.
    far = FSDPlanner().update(FSDInputs(v_ego=12.0, traffic_light=TL_YELLOW, stop_line_m=40.0))
    self.assertIn("traffic_light_stop", far.reasons)
    out = p.update(FSDInputs(v_ego=16.0, traffic_light=TL_YELLOW, stop_line_m=8.0))
    self.assertNotIn("traffic_light_stop", out.reasons)

  def test_yellow_comfortable_stops(self):
    p = FSDPlanner()
    out = p.update(FSDInputs(v_ego=10.0, traffic_light=TL_YELLOW, stop_line_m=35.0))
    self.assertIn("traffic_light_stop", out.reasons)


class TestYieldAndRoundabout(unittest.TestCase):
  def test_stop_sign(self):
    p = FSDPlanner()
    out = p.update(FSDInputs(v_ego=10.0, stop_sign=True, stop_line_m=16.0))
    self.assertIn("stop_sign", out.reasons)

  def test_give_way(self):
    p = FSDPlanner()
    out = p.update(FSDInputs(v_ego=12.0, give_way=True))
    self.assertIn("yield", out.reasons)

  def test_roundabout_left_priority(self):
    p = FSDPlanner()
    out = p.update(FSDInputs(v_ego=10.0, roundabout=True, roundabout_left_occupied=True))
    self.assertIn("yield", out.reasons)
    self.assertIn("left", out.advisory.lower())


class TestVRUAndHazards(unittest.TestCase):
  def test_pedestrian_stops(self):
    p = FSDPlanner()
    out = p.update(FSDInputs(v_ego=12.0, pedestrian_in_path=True, lead_present=True, lead_d_rel=18.0))
    self.assertIn("vru_stop", out.reasons)
    self.assertGreaterEqual(out.a_target, TESLA_ACCEL_MIN)

  def test_cyclist_and_animal(self):
    p = FSDPlanner()
    self.assertIn("vru_stop", p.update(FSDInputs(v_ego=8.0, cyclist_in_path=True)).reasons)
    self.assertIn("vru_stop", p.update(FSDInputs(v_ego=8.0, animal_in_path=True)).reasons)

  def test_emergency_yields_right(self):
    p = FSDPlanner()
    out = p.update(FSDInputs(v_ego=25.0, emergency_vehicle=True, lane_to_right=True, right_blindspot=False))
    self.assertEqual(out.proposed_lane_change, "right")
    self.assertEqual(out.auto_lane_change, "none")
    out2 = p.update(FSDInputs(v_ego=25.0, emergency_vehicle=True, lane_to_right=True, right_blinker=True))
    self.assertEqual(out2.auto_lane_change, "right")

  def test_emergency_das_side_and_leadtwo(self):
    p = FSDPlanner()
    out = p.update(FSDInputs(
      v_ego=22.0, das_side_left=True, left_blindspot=True,
      lead_two_present=True, lead_two_v=30.0, lane_to_right=True,
    ))
    self.assertEqual(out.proposed_lane_change, "right")
    self.assertEqual(out.auto_lane_change, "none")
    self.assertTrue("Emergency" in out.advisory or "indicator" in out.advisory)

  def test_hazards_ahead_slow(self):
    p = FSDPlanner()
    out = p.update(FSDInputs(v_ego=22.0, hazards_ahead=True))
    self.assertIn("hazards_ahead", out.reasons)


class TestLaneChangeAndNav(unittest.TestCase):
  def test_bsm_blocks_auto_lc(self):
    p = FSDPlanner()
    out = p.update(FSDInputs(v_ego=25.0, slower_lead=True, lane_to_left=True, left_blindspot=True))
    self.assertEqual(out.auto_lane_change, "none")

  def test_auto_lc_left_when_clear(self):
    p = FSDPlanner()
    out = p.update(FSDInputs(v_ego=25.0, slower_lead=True, lane_to_left=True, left_blindspot=False))
    self.assertEqual(out.proposed_lane_change, "left")
    self.assertEqual(out.auto_lane_change, "none")
    self.assertTrue(out.lane_change_chime)
    out2 = p.update(FSDInputs(v_ego=25.0, slower_lead=True, lane_to_left=True, left_blinker=True))
    self.assertEqual(out2.auto_lane_change, "left")

  def test_auto_lc_blinker_off_never_executes(self):
    p = FSDPlanner()
    out = p.update(FSDInputs(v_ego=25.0, slower_lead=True, lane_to_left=True, left_blinker=False, stalk_left=False))
    self.assertEqual(out.auto_lane_change, "none")
    self.assertNotEqual(out.desire, "laneChangeLeft")

  def test_stalk_executes_proposed_lc(self):
    p = FSDPlanner()
    p.update(FSDInputs(v_ego=25.0, slower_lead=True, lane_to_left=True))
    out = p.update(FSDInputs(v_ego=25.0, slower_lead=True, lane_to_left=True, stalk_left=True))
    self.assertEqual(out.auto_lane_change, "left")

  def test_nav_selects_left_lane_for_left_turn(self):
    p = FSDPlanner()
    out = p.update(FSDInputs(
      v_ego=16.0, nav_desire="turnLeft", nav_maneuver_m=90.0, nav_maneuver_type="turn",
      lane_to_left=True, left_blindspot=False,
    ))
    self.assertEqual(out.proposed_lane_change, "left")
    self.assertEqual(out.auto_lane_change, "none")
    out2 = p.update(FSDInputs(
      v_ego=16.0, nav_desire="turnLeft", nav_maneuver_m=90.0, nav_maneuver_type="turn",
      lane_to_left=True, left_blinker=True,
    ))
    self.assertEqual(out2.auto_lane_change, "left")
    self.assertEqual(out2.desire, "laneChangeLeft")

  def test_unprotected_left_yields(self):
    p = FSDPlanner()
    out = p.update(FSDInputs(
      v_ego=6.0, nav_desire="turnLeft", nav_maneuver_m=20.0, unprotected_turn=True,
      lead_present=True, lead_d_rel=12.0,
    ))
    self.assertIn("unprotected_yield", out.reasons)

  def test_unprotected_das_cross_traffic(self):
    p = FSDPlanner()
    out = p.update(FSDInputs(
      v_ego=6.0, nav_desire="turnLeft", nav_maneuver_m=20.0, unprotected_turn=True,
      das_cross_left=True,
    ))
    self.assertIn("unprotected_yield", out.reasons)

  def test_uturn_slows(self):
    p = FSDPlanner()
    out = p.update(FSDInputs(v_ego=10.0, u_turn=True, nav_maneuver_m=30.0, nav_desire="turnLeft"))
    self.assertLessEqual(out.v_cap_ms, 12.0 * KPH_TO_MS + 0.01)

  def test_desire_mapper(self):
    self.assertEqual(desire_to_nav("turn", "left"), "turnLeft")
    self.assertEqual(desire_to_nav("off ramp", "right"), "turnRight")
    self.assertEqual(mapbox_steps_to_desire("roundabout", "left"), "turnLeft")


class TestSpeedWeatherFollow(unittest.TestCase):
  def test_profiles(self):
    self.assertGreater(profile_follow_s(SpeedProfile.CHILL), profile_follow_s(SpeedProfile.HURRY))
    self.assertEqual(auto_max_speed_kph(100.0, SpeedProfile.STANDARD, 0.0), 100.0)
    self.assertEqual(auto_max_speed_kph(100.0, SpeedProfile.CHILL, 0.0), 95.0)

  def test_weather_caps(self):
    self.assertEqual(weather_speed_cap_kph(wipers_active=True, fog=False, sand=False, night=False, posted_kph=120), 80.0)
    self.assertEqual(weather_speed_cap_kph(wipers_active=False, fog=True, sand=False, night=False, posted_kph=120), 60.0)

  def test_a_lower_limit_or_rain_slows_gently(self):
    """Rain used to count as a hazard and braked at the limit."""
    cases: dict[str, dict[str, Any]] = {"limit": {"posted_limit_kph": 40.0}, "rain": {"posted_limit_kph": 120.0, "wipers_active": True},
                                        "fog": {"posted_limit_kph": 120.0, "fog": True}}
    for name, inputs in cases.items():
      with self.subTest(name):
        p = FSDPlanner()
        lowest = min(p.update(FSDInputs(v_ego=30.0, long_active=True, stock_plan=True, **inputs)).a_target for _ in range(60))
        self.assertAlmostEqual(lowest, -1.2)

  def test_follow_gap_brakes(self):
    p = FSDPlanner(profile=SpeedProfile.CHILL)
    out = p.update(FSDInputs(v_ego=20.0, lead_present=True, lead_d_rel=12.0, lead_v=20.0))
    self.assertIn("follow_gap", out.reasons)


class TestConstructionSchoolMergeNarrow(unittest.TestCase):
  def test_cones_pass_around(self):
    p = FSDPlanner()
    out = p.update(FSDInputs(v_ego=20.0, cone_in_path=True, lane_to_left=True))
    self.assertEqual(out.proposed_lane_change, "left")
    self.assertEqual(out.auto_lane_change, "none")

  def test_school_bus(self):
    p = FSDPlanner()
    out = p.update(FSDInputs(v_ego=12.0, school_bus=True, lead_present=True, lead_d_rel=20.0))
    self.assertIn("school_bus", out.reasons)

  def test_double_parked(self):
    p = FSDPlanner()
    out = p.update(FSDInputs(v_ego=8.0, double_parked=True, double_parked_side="right", lane_to_left=True))
    self.assertEqual(out.proposed_lane_change, "left")
    self.assertEqual(out.auto_lane_change, "none")

  def test_narrow_oncoming(self):
    p = FSDPlanner()
    out = p.update(FSDInputs(v_ego=12.0, oncoming_narrow=True))
    self.assertIn("narrow_oncoming", out.reasons)
    self.assertLess(out.lateral_offset_m, 0.0)

  def test_merge_waits_for_a_gap(self):
    p = FSDPlanner()
    for _ in range(60):
      out = p.update(FSDInputs(v_ego=20.0, v_cruise=27.0, merge=True, posted_limit_kph=100.0, left_blinker=True, left_blindspot=True,
                               lane_to_left=True, front_measured=True))
    self.assertTrue(out.hold_indicator)
    self.assertIn("match_gap", out.reasons)
    self.assertLess(out.a_target, 0.0)

  def test_merge_speed_follows_the_limit(self):
    for measured, kph in ((True, 100.0), (False, 90.0)):
      out = FSDPlanner().update(FSDInputs(v_ego=20.0, merge=True, posted_limit_kph=100.0, front_measured=measured))
      self.assertAlmostEqual(out.v_cap_ms * 3.6, kph)

  def test_toll_holds_lane(self):
    p = FSDPlanner()
    out = p.update(FSDInputs(v_ego=25.0, toll_gantry=True, slower_lead=True, lane_to_left=True))
    self.assertFalse(out.allow_lane_change_left)
    self.assertEqual(out.auto_lane_change, "none")

  def test_pothole_and_debris(self):
    p = FSDPlanner()
    self.assertLessEqual(p.update(FSDInputs(v_ego=20.0, pothole=True)).v_cap_ms, 40.0 * KPH_TO_MS + 0.01)
    self.assertIn("debris", p.update(FSDInputs(v_ego=16.0, debris_in_path=True)).reasons)


class TestMRMAndPark(unittest.TestCase):
  def test_mrm_slow_to_stop(self):
    p = FSDPlanner()
    out = p.update(FSDInputs(v_ego=20.0, dm_no_response=True))
    self.assertTrue(out.mrm_active)
    self.assertLess(out.a_target, 0.0)
    self.assertGreaterEqual(out.a_target, TESLA_ACCEL_MIN)

  def test_mrm_cancels_on_driver_input(self):
    p = FSDPlanner()
    p.update(FSDInputs(v_ego=20.0, dm_no_response=True))
    out = p.update(FSDInputs(v_ego=18.0, dm_no_response=True, brake_pressed=True))
    self.assertFalse(out.mrm_active)

  def test_park_cannot_start(self):
    p = FSDPlanner()
    out = p.update(FSDInputs(v_ego=0.0, in_park=True, gear_drive=False))
    self.assertTrue(out.should_stop)
    self.assertIn("not_in_drive", out.reasons)

  def test_map_cap_never_hard_brakes_alone(self):
    p = FSDPlanner()
    out = p.update(FSDInputs(v_ego=33.0, map_v_cap_kph=80.0, map_camera_ahead=True, posted_limit_kph=120.0))
    self.assertGreaterEqual(out.a_target, -0.8 - 1e-6)
    self.assertIn("map_speed_cap", out.reasons)

  def test_map_does_not_block_vision_stop(self):
    p = FSDPlanner()
    out = None
    for _ in range(20):
      out = p.update(FSDInputs(v_ego=12.0, map_v_cap_kph=80.0, pedestrian_in_path=True, lead_present=True, lead_d_rel=8.0))
    self.assertTrue(out.should_stop or out.a_target < -0.8)

  def test_impossible_reasons_documented(self):
    for key in ("start_from_park", "autopark", "summon", "actually_smart_summon", "command_hazards"):
      self.assertIn(key, IMPOSSIBLE_THROUGH_COMMA)
      self.assertGreater(len(IMPOSSIBLE_THROUGH_COMMA[key]), 40)


class TestOfflineNav(unittest.TestCase):
  def test_dubai_marina_route(self):
    r = UAEOfflineRouter()
    plan = r.route(25.1972, 55.2744, 25.0805, 55.1403)
    self.assertTrue(plan.valid)
    self.assertGreater(plan.distance_m, 1000.0)
    inst = r.instruction_at(plan, 25.1972, 55.2744)
    self.assertTrue(inst["valid"])
    self.assertIn("desire", inst)

  def test_abu_dhabi_from_dubai(self):
    r = UAEOfflineRouter()
    plan = r.route(25.1972, 55.2744, 24.4764, 54.3705)
    self.assertTrue(plan.valid)
    self.assertGreater(plan.distance_m, 50000.0)

  def test_full_graph_is_loaded(self):
    self.assertGreater(len(UAEOfflineRouter().nodes), 100_000)

  def test_al_ain_has_its_local_streets(self):
    r = UAEOfflineRouter()
    city = {n.id for n in r.nodes.values() if 24.00 <= n.lat <= 24.45 and 55.45 <= n.lon <= 55.95}
    self.assertGreater(len(city & r._main_component), 25_000)
    # Al Buraimi, across the border in Oman, is not on the map
    self.assertFalse([n for n in city if math.dist((r.nodes[n].lat, r.nodes[n].lon), (24.25, 55.79)) < 0.01])
    # A house in Al Yahar, on a residential street
    plan = r.route(24.2220, 55.7820, 24.2250, 55.5500)
    self.assertLess(math.dist((plan.steps[-1].lat, plan.steps[-1].lon), (24.2250, 55.5500)), 0.01)
    self.assertTrue(20_000 < plan.distance_m < 35_000, plan.distance_m)
    # Twice this far when a piece of a roundabout is missing
    self.assertLess(r.route(24.2220, 55.7820, 24.2990, 55.7700).distance_m, 15_000)

  def test_route_follows_the_bends(self):
    # Up Jebel Hafeet, where the junctions are far apart
    plan = UAEOfflineRouter().route(24.1780, 55.7390, 24.0590, 55.7770)
    for step, after in itertools.pairwise(plan.steps):
      points = [(step.lat, step.lon), *step.shape, (after.lat, after.lon)]
      drawn = sum(haversine_m(*a, *b) for a, b in itertools.pairwise(points))
      self.assertAlmostEqual(drawn, step.distance_m, delta=5.0 + 0.03 * step.distance_m)

  def test_routing_does_not_block_the_planner(self):
    release = threading.Event()
    runtime = FSDRuntime()
    plan = runtime.router.route(25.1972, 55.2744, 25.0805, 55.1403)

    def slow_route(*_):
      release.wait(10.0)
      return plan

    runtime.planner.enable_nav = True
    runtime.params = SimpleNamespace(get=lambda _key: {"latitude": 25.0805, "longitude": 55.1403})
    sm = SimpleNamespace(alive={"navInstruction": False})
    with patch.object(runtime.router, "route", slow_route):
      self.assertEqual(runtime._nav(sm, 25.1972, 55.2744), ("none", float("inf"), ""))  # returns while the route is worked out
      release.set()
      assert runtime._route_thread is not None
      runtime._route_thread.join(10.0)
    self.assertLess(runtime._nav(sm, 25.1972, 55.2744)[1], float("inf"))

  def test_nearest_node_in_a_dead_end(self):
    # The car park is closest to the start but no road leads out of it
    nodes = [{"id": i, "lat": 25.0, "lon": 55.0 + x} for i, x in (("park", 0.0), ("gate", 0.001), ("road", 0.002), ("mid", 0.1), ("goal", 0.2))]
    plan = UAEOfflineRouter({"nodes": nodes, "edges": [
      {"from": "park", "to": "gate"}, {"from": "road", "to": "gate", "bidirectional": False},
      {"from": "road", "to": "mid"}, {"from": "mid", "to": "goal"},
    ]}).route(25.0, 55.0, 25.0, 55.2)
    self.assertEqual([s.node_id for s in plan.steps], ["road", "mid", "goal"])

  def test_exit_maneuver_on_barsha(self):
    r = UAEOfflineRouter()
    plan = r.route(25.1846, 55.2535, 25.1181, 55.2006)
    self.assertTrue(plan.valid)
    types = {s.maneuver_type for s in plan.steps}
    self.assertTrue(types & {"off ramp", "turn", "continue", "arrive"})


if __name__ == "__main__":
  unittest.main()
