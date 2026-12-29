"""Tests of the road test itself: road users, what can be seen, the driver models, the camera model, scoring and the catalogue."""
import importlib.util
import math
import unittest
from collections import Counter
from pathlib import Path

import numpy as np

from tools.heliora_sim.perception import RANGE_M
from tools.heliora_sim.physics import DT_MODEL, DT_SIM, EgoState
from tools.heliora_sim.road_test.car import Camera, _lead_prob
from tools.heliora_sim.road_test.drive import LANE_ROOM_M, Drive, Result, _Plant, _score, drive, harsh_limits
from tools.heliora_sim.road_test.human import CAR_LIMIT, SKILLED, G, needed_decel
from tools.heliora_sim.road_test.run import run_named, totals
from tools.heliora_sim.road_test.sight import visible
from tools.heliora_sim.road_test.situations import FAMILIES, all_scenarios
from tools.heliora_sim.road_test.situations.build import user
from tools.heliora_sim.road_test.world import KPH, LANE_M, At, Cross, Fault, Gap, Scenario, Shift, Speed, Then, Tta, overlap_m


def advance(actor, seconds, ego_s=0.0, ego_v=0.0, t0=0.0):
  for i in range(round(seconds / DT_SIM)):
    actor.step(t0 + i * DT_SIM, DT_SIM, ego_s, 0.0, ego_v)
  return actor


def scene(kph=60, **kw):
  return Scenario("test", "case", "test", "", kph, **kw)


def scored(accel, speed, emergency=None, hazard_t=math.inf):
  out = Drive("car")
  accel = np.asarray(accel, dtype=float)
  _score(out, accel, np.full(len(accel), float(speed)), np.zeros(len(accel), bool) if emergency is None else emergency, hazard_t)
  return out


def ramp(*points):
  """Acceleration over time from (seconds, value) points."""
  t = np.arange(0.0, points[-1][0], DT_SIM)
  return np.interp(t, [p[0] for p in points], [p[1] for p in points])


class TestRoadUsers(unittest.TestCase):
  def test_gap_is_bumper_to_bumper(self):
    self.assertAlmostEqual(user("a", 30, 0).gap(0.0), 30.0)
    self.assertAlmostEqual(user("a", 30, 0, kind="truck").gap(0.0), 30.0)

  def test_a_negative_gap_starts_behind(self):
    self.assertLess(user("a", -10, 0).s, -10.0)

  def test_keeps_its_speed_without_steps(self):
    car = advance(user("a", 0, 36), 5)
    self.assertAlmostEqual(car.gap(0.0), 50.0, delta=0.2)

  def test_speed_change_respects_its_rate(self):
    car = advance(user("a", 50, 72, steps=[(At(0), Speed(0, 4.0))]), 2)
    self.assertAlmostEqual(car.v, 12.0, delta=0.1)
    self.assertAlmostEqual(car.a, -4.0, delta=0.01)

  def test_speed_change_stops_at_the_target(self):
    car = advance(user("a", 50, 36, steps=[(At(0), Speed(0, 5.0))]), 6)
    self.assertEqual((car.v, car.a), (0.0, 0.0))

  def test_shift_is_smooth_and_ends_in_place(self):
    car, seen = user("a", 50, 36, LANE_M, [(At(0), Shift(0, 3))]), []
    for i in range(400):
      car.step(i * DT_SIM, DT_SIM, 0.0, 0.0, 0.0)
      seen.append(car.vd)
    self.assertAlmostEqual(car.d, 0.0, places=6)
    self.assertLess(np.abs(np.diff(seen)).max(), 0.05)

  def test_cross_moves_at_a_constant_speed(self):
    person = advance(user("a", 50, 0, -4, [(At(0), Cross(4, 1.5))], "pedestrian"), 2)
    self.assertAlmostEqual(person.d, -1.0, delta=0.02)

  def test_gap_trigger(self):
    car = user("a", 50, 0, steps=[(Gap(20), Speed(5, 9))])
    advance(car, 1, ego_s=0.0)
    self.assertIsNone(car.first_move_t)
    advance(car, 1, ego_s=31.0)
    self.assertIsNotNone(car.first_move_t)

  def test_time_to_arrival_trigger_uses_closing_speed(self):
    car = user("a", 50, 36, steps=[(Tta(3), Speed(0, 9))])
    car.step(0.0, DT_SIM, 0.0, 0.0, 20.0)
    self.assertIsNone(car.first_move_t)  # 50 m at 10 m/s
    car.step(0.01, DT_SIM, 0.0, 0.0, 30.0)
    self.assertIsNotNone(car.first_move_t)

  def test_then_waits_for_the_step_before(self):
    car = user("a", 50, 36, steps=[(At(2), Speed(5, 9)), (Then(1), Speed(0, 9))])
    advance(car, 2.9)
    self.assertAlmostEqual(car.v, 5.0)
    advance(car, 2, t0=2.9)
    self.assertAlmostEqual(car.v, 0.0)

  def test_a_follower_stops_behind_a_stopping_ego(self):
    tail = user("tail", -25, 50, follows_ego=True)
    ego_s, ego_v = 0.0, 50 * KPH
    for i in range(1500):
      ego_v = max(0.0, ego_v - 2.0 * DT_SIM)
      ego_s += ego_v * DT_SIM
      tail.step(i * DT_SIM, DT_SIM, ego_s, 0.0, ego_v)
    self.assertGreater(ego_s - tail.s, 5.5)  # bumper to bumper would be 4.8 m
    self.assertLess(tail.v, 1.0)

  def test_overlap(self):
    self.assertGreater(overlap_m(0.0, 1.9, 1.9), 0.0)
    self.assertLess(overlap_m(0.0, 2.0, 1.9), 0.0)


class TestSight(unittest.TestCase):
  def sees(self, actor, others=(), range_m=110.0):
    return visible(actor, [actor, *others], 0.0, 0.0, range_m)

  def test_range(self):
    self.assertTrue(self.sees(user("a", 100, 0)))
    self.assertFalse(self.sees(user("a", 120, 0)))

  def test_own_sight_distance(self):
    self.assertFalse(self.sees(user("a", 60, 0, sight_m=50)))
    self.assertTrue(self.sees(user("a", 45, 0, sight_m=50)))

  def test_a_lead_hides_what_is_right_in_front_of_it(self):
    self.assertFalse(self.sees(user("a", 60, 0), [user("lead", 20, 0)]))

  def test_a_lead_does_not_hide_the_next_lane(self):
    self.assertTrue(self.sees(user("a", 60, 0, LANE_M), [user("lead", 20, 0)]))

  def test_a_standing_bus_hides_a_person_in_front_of_it(self):
    person = user("a", 33.5, 0, -3.2, kind="pedestrian")
    self.assertFalse(self.sees(person, [user("bus", 20, 0, -3.4, kind="bus")]))

  def test_a_person_does_not_hide_a_car(self):
    self.assertTrue(self.sees(user("a", 60, 0), [user("p", 10, 0, kind="pedestrian")]))

  def test_behind_is_not_visible(self):
    self.assertFalse(self.sees(user("a", -10, 0)))


class TestDriverModels(unittest.TestCase):
  def test_skilled_driver_matches_regulation_157(self):
    self.assertEqual((SKILLED.judge_s, SKILLED.react_s, SKILLED.ramp_s), (0.4, 0.75, 0.6))
    self.assertAlmostEqual(SKILLED.brake / G, 0.774)
    self.assertAlmostEqual(SKILLED.brake / SKILLED.ramp_s, 12.65, delta=0.01)

  def test_car_limit_is_the_cars_own(self):
    from openpilot.selfdrive.controls.lib.heliora_longitudinal_safety import TESLA_ACCEL_MIN
    self.assertEqual(-CAR_LIMIT.brake, TESLA_ACCEL_MIN)

  def test_needed_decel(self):
    self.assertAlmostEqual(needed_decel(20.0, 0.0, 0.0, 52.0, 7.6), 4.0)
    self.assertEqual(needed_decel(20.0, 25.0, 0.0, 10.0, 7.6), 0.0)
    self.assertGreater(needed_decel(20.0, 20.0, -6.0, 15.0, 7.6), 2.0)  # not closing yet, but it will

  def test_reaction_time(self):
    hidden = scene(50, actors=[user("wall", 200, 0, sight_m=30)], duration=20)
    ran = drive(hidden, None, "human", keep_trace=True)
    seen_t = next(t for t, s, *_ in ran.trace if 200 - s <= 30)
    braked_t = next(t for t, _s, _v, a, *_ in ran.trace if a < -1.0)
    self.assertAlmostEqual(braked_t - seen_t, 1.15, delta=0.25)

  def test_does_not_brake_on_an_empty_road(self):
    self.assertAlmostEqual(drive(scene(100), None, "human").max_decel, 0.0, places=3)

  def test_stops_behind_a_queue(self):
    ran = drive(scene(100, actors=[user("queue", 300, 0)], duration=40), None, "human")
    self.assertFalse(ran.collision)
    self.assertLess(ran.end_kph, 2.0)
    self.assertLess(ran.max_decel, 4.0)

  def test_night_shortens_what_it_sees(self):
    wall = [user("wall", 300, 0)]
    day, night = (drive(scene(120, actors=wall, weather=w), None, "human") for w in ("day", "night"))
    self.assertFalse(day.collision)
    self.assertGreater(night.max_decel, day.max_decel)

  def test_the_human_brakes_harder_than_the_car_can(self):
    late = scene(80, actors=[user("wall", 150, 0, sight_m=68)])
    self.assertFalse(drive(late, None, "human").collision)
    self.assertTrue(drive(late, None, "limit").collision)


class TestCamera(unittest.TestCase):
  def reports(self, sc, seconds=2.0):
    camera, ego = Camera(sc), EgoState(v=sc.v_kph / 3.6)
    return [camera.update(i * DT_MODEL, sc.actors, ego) for i in range(round(seconds / DT_MODEL))]

  def test_reports_arrive_late(self):
    out = self.reports(scene(actors=[user("a", 40, 60)]))
    self.assertEqual([len(v) for v, _ in out[:5]], [0, 0, 0, 1, 1])

  def test_errors_are_small_and_centred(self):
    out = self.reports(scene(actors=[user("a", 60, 60)]), 60)
    gaps = [v[0]["gap"] for v, _ in out if v]
    self.assertAlmostEqual(np.mean(gaps), 60, delta=1.5)
    self.assertLess(np.std(gaps), 4.0)

  def test_range_is_the_simulators(self):
    limit = RANGE_M["vehicle"]["day"]
    self.assertFalse(self.reports(scene(actors=[user("a", limit + 5, 0)]))[-1][0])
    self.assertTrue(self.reports(scene(actors=[user("a", limit - 5, 0)]))[-1][0])

  def test_people_are_reported_apart_from_vehicles(self):
    vehicles, small = self.reports(scene(actors=[user("p", 30, 0, kind="pedestrian")]))[-1]
    self.assertEqual((len(vehicles), len(small)), (0, 1))

  def test_dropout_and_ghost(self):
    faults = (Fault("dropout", 0.5, 0.5), Fault("ghost", 1.5, 0.2, 25.0))
    out = self.reports(scene(actors=[user("a", 40, 60)], faults=faults))
    counts = [len(v) for v, _ in out]
    self.assertIn(0, counts[10:20])
    self.assertEqual(max(counts), 2)
    self.assertEqual(counts[-1], 1)

  def test_frozen_repeats_the_last_report(self):
    out = self.reports(scene(actors=[user("a", 40, 60)], faults=(Fault("frozen", 1.0, 0.5),)))
    self.assertTrue(all(o is out[19] for o in out[20:29]))

  def test_scaled_distance_and_biased_speed(self):
    faults = (Fault("range_scale", 0, 9, 1.5), Fault("speed_bias", 0, 9, 3.0))
    obj = self.reports(scene(actors=[user("a", 40, 0)], faults=faults))[-1][0][0]
    self.assertAlmostEqual(obj["gap"], 60, delta=6)
    self.assertAlmostEqual(obj["v"], 3.0, delta=1.5)

  def test_same_noise_every_time_and_other_noise_with_another_seed(self):
    a, b, c = (self.reports(scene(actors=[user("a", 40, 60)], seed=s))[-1][0][0]["gap"] for s in (0, 0, 1))
    self.assertEqual(a, b)
    self.assertNotEqual(a, c)

  def test_what_counts_as_a_lead(self):
    self.assertGreater(_lead_prob(0.0, 1.9), 0.9)
    self.assertAlmostEqual(_lead_prob(1.6, 1.9), 0.5, places=2)
    self.assertLess(_lead_prob(LANE_M, 2.5), 0.1)
    self.assertGreater(_lead_prob(2.0, 4.6), 0.9)  # a car across the lane


class TestPlant(unittest.TestCase):
  def test_slippery_road_limits_braking(self):
    plant = _Plant(scene(80, friction=0.3))
    for _ in range(200):
      plant.drive(0.0, -3.48)
    self.assertAlmostEqual(plant.state.a, -0.3 * G * 0.9, delta=0.01)

  def test_downhill_leaves_less_braking(self):
    flat, hill = _Plant(scene(80, friction=0.3)), _Plant(scene(80, friction=0.3, grade=-0.08))
    for _ in range(300):
      flat.drive(0.0, -3.48)
      hill.drive(0.0, -3.48)
    self.assertGreater(hill.state.v, flat.state.v + 1.0)

  def test_the_car_makes_up_for_a_slope(self):
    plant = _Plant(scene(80, grade=0.08))
    for _ in range(500):
      plant.drive(0.0, 0.0)
    self.assertAlmostEqual(plant.state.v * 3.6, 80, delta=0.1)


class TestScoring(unittest.TestCase):
  def test_gentle_braking_is_not_harsh(self):
    out = scored(ramp((0, 0), (2, 0), (4, -2), (6, -2), (8, 0)), 25)
    self.assertEqual((out.harsh_brakes, out.over_iso), (0, False))
    self.assertAlmostEqual(out.max_decel, 2.0, delta=0.02)
    self.assertAlmostEqual(out.max_jerk, 1.0, delta=0.05)

  def test_a_stab_at_the_brake_is_harsh(self):
    out = scored(ramp((0, 0), (2, 0), (2.3, -3.4), (5, -3.4)), 25)
    self.assertGreater(out.harsh_brakes, 0)
    self.assertTrue(out.over_iso)

  def test_limits_are_the_gates(self):
    path = Path(__file__).resolve().parents[4] / "scripts/holdout_metrics.py"
    spec = importlib.util.spec_from_file_location("gate_metrics", path)
    gate = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(gate)
    for v in (0.0, 4.0, 5.0, 8.0, 12.5, 19.0, 20.0, 35.0):
      np.testing.assert_allclose(harsh_limits(v), gate.harsh_limits(v))

  def test_an_emergency_is_not_harsh(self):
    accel = ramp((0, 0), (2, 0), (2.3, -3.4), (5, -3.4))
    self.assertEqual(scored(accel, 25, np.ones(len(accel), bool)).harsh_brakes, 0)

  def test_slow_traffic_may_brake_harder(self):
    accel = ramp((0, 0), (2, 0), (3.2, -4.4), (5, -4.4))
    self.assertTrue(scored(accel, 25).over_iso)
    self.assertFalse(scored(accel, 4).over_iso)

  def test_pumping_the_brake_counts_as_pulses(self):
    self.assertEqual(scored(ramp((0, 0), (1, -1.5), (2, 0), (3, -1.5), (4, 0), (5, -1.5), (6, 0)), 15).pulses, 2)
    self.assertEqual(scored(ramp((0, 0), (1, -1.5), (6, -1.5), (7, 0)), 15).pulses, 0)

  def test_brakes_far_apart_are_not_pulses(self):
    self.assertEqual(scored(ramp((0, 0), (1, -1.5), (2, 0), (9, 0), (10, -1.5), (11, 0)), 15).pulses, 0)

  def test_time_to_brake(self):
    self.assertAlmostEqual(scored(ramp((0, 0), (3, 0), (4, -2), (6, -2)), 20, hazard_t=2.0).brake_t, 1.3, delta=0.02)

  def result(self, car=None, human=None, limit=None, sight=None, **kw):
    drives = [Drive("x", **(d or {})) for d in (car, human, limit, sight)]
    return Result(scene(**kw), *drives)

  def test_an_avoidable_collision_is_a_problem(self):
    self.assertEqual(self.result({"collision": "a", "impact_kph": 20}).problems, ["collision"])

  def test_a_collision_that_the_human_has_too_is_not(self):
    hit = {"collision": "a", "impact_kph": 20}
    self.assertEqual(self.result(hit, hit).problems, [])
    self.assertEqual(self.result(hit | {"impact_kph": 50}, hit).problems, ["collision"])

  def test_causes(self):
    hit = {"collision": "a", "impact_kph": 20}
    self.assertEqual(self.result(hit).cause, "planning")
    self.assertEqual(self.result(hit, None, None, hit).cause, "camera_range")
    self.assertEqual(self.result(hit, None, hit, hit).cause, "brake_limit")
    self.assertEqual(self.result(hit | {"hit_was_reported": False}).cause, "not_detected")

  def test_rear_end_only_counts_when_the_human_avoids_it(self):
    hit = {"collision": "tail", "hit_from_behind": True}
    self.assertEqual(self.result(hit).problems, ["rear_ended"])
    self.assertEqual(self.result(hit, hit).problems, [])

  def test_other_problems(self):
    self.assertEqual(self.result({"max_decel": 2.0}, no_brake=True).problems, ["false_brake"])
    self.assertEqual(self.result({"max_decel": 2.0}).problems, [])
    self.assertEqual(self.result({"stuck": True}, must_go=True).problems, ["stuck"])
    self.assertEqual(self.result({"bump_kph": 40}, bumps=(50.0,)).problems, ["bump_too_fast"])
    self.assertEqual(self.result({"lane_departure": True}).problems, ["lane_departure"])
    self.assertEqual(self.result({"tailgating_s": 5.0}).problems, ["tailgating"])
    self.assertEqual(self.result({"tailgating_s": 5.0}, {"tailgating_s": 4.5}).problems, [])

  def test_room_in_the_lane(self):
    self.assertAlmostEqual(LANE_ROOM_M, 0.836, places=3)


class TestCatalogue(unittest.TestCase):
  @classmethod
  def setUpClass(cls):
    cls.scenarios = all_scenarios()

  def test_names_are_unique(self):
    self.assertEqual([n for n, c in Counter(sc.name for sc in self.scenarios).items() if c > 1], [])

  def test_situations_differ(self):
    abouts = [s.about for group in FAMILIES.values() for s in group]
    self.assertEqual(len(abouts), len(set(abouts)))
    self.assertGreaterEqual(len(abouts), 115)
    self.assertGreaterEqual(len(self.scenarios), 399)

  def test_each_call_gives_fresh_road_users(self):
    sc = all_scenarios("traffic")[0]
    drive(sc, None, "human")
    self.assertEqual(sc.actors[0].s, all_scenarios("traffic")[0].actors[0].s)

  def test_values_are_sensible(self):
    for sc in self.scenarios:
      with self.subTest(sc.name):
        self.assertIn(sc.weather, ("day", "night", "haze"))
        self.assertTrue(0 <= sc.v_kph <= 140 and 5 <= sc.duration <= 130)
        self.assertTrue(0.2 <= sc.friction <= 1.0)
        self.assertEqual(len({a.name for a in sc.actors}), len(sc.actors))

  def test_hazards_need_a_reaction_and_quiet_scenes_do_not(self):
    """A car that does nothing has to hit something, or the scenario tests nothing."""
    for sc in self.scenarios:
      if sc.v_kph == 0.0 or sc.mild or sc.bumps:
        continue
      with self.subTest(sc.name):
        self.assertEqual(bool(drive(sc, None, "asleep").collision), not sc.no_brake)

  def test_a_skilled_driver_avoids_nearly_all_of_them(self):
    hits = {sc.name for sc in self.scenarios if (d := drive(sc, None, "human")).collision and not d.hit_from_behind}
    self.assertLessEqual(len(hits), 8, hits)


class TestCar(unittest.TestCase):
  def test_results_do_not_depend_on_what_ran_before(self):
    job = ("cuts_in_then_brakes__70", "shipped", 0)
    first = run_named(job)
    run_named(("neighbour_drifts_close__60_left", "options", 0))
    self.assertEqual(first, run_named(job))

  def test_options_reach_the_car(self):
    shipped, options = (run_named(("person_crosses__30", mode, 0))["car"] for mode in ("shipped", "options"))
    self.assertFalse(shipped["hit_was_reported"])
    self.assertFalse(options["collision"])

  def test_the_lateral_buffer_moves_the_car_only_when_it_is_on(self):
    shipped, options = (run_named(("neighbour_drifts_close__100_left", mode, 0))["car"] for mode in ("shipped", "options"))
    self.assertEqual(shipped["max_shift_m"], 0.0)
    self.assertGreater(options["max_shift_m"], 0.1)
    self.assertGreater(options["min_side_gap_m"], shipped["min_side_gap_m"] + 0.1)

  def test_braking_stays_within_the_cars_limit(self):
    for name in ("brake_check__110", "stopped_in_the_dark__90_night_truck"):
      self.assertLessEqual(run_named((name, "shipped", 0))["car"]["max_decel"], 3.49)

  def test_totals_count_what_the_rows_say(self):
    rows = [run_named((n, "shipped", 0)) for n in ("person_crosses__30", "moving_off__gentle")]
    result = totals(rows)
    self.assertEqual((result["scenarios"], result["passed"], result["problems"]), (2, 1, {"collision": 1}))
    self.assertEqual(result["collision_causes"], {"not_detected": 1})


if __name__ == "__main__":
  unittest.main()
