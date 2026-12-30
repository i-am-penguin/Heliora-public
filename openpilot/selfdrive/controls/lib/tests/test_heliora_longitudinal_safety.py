"""Unit tests for Heliora longitudinal safety overlay."""
from __future__ import annotations

import unittest
from types import SimpleNamespace

import numpy as np

from openpilot.selfdrive.controls.lib.heliora_longitudinal_safety import (
  TESLA_ACCEL_MAX,
  TESLA_ACCEL_MIN,
  HelioraLongitudinalSafety,
  COMFORT_JERK_LIMIT,
  LeadCandidate,
  actor_is_cut_in,
  actor_is_pedestrian,
  clip_accel,
  escalate_braking,
  governor_speed_ms,
  is_physically_unstoppable,
  leads_from_object_tracks,
  lead_two_is_cut_in,
  reliable_range_m,
  required_gap,
  select_controlling_lead,
  stopping_distance,
  time_to_collision,
)


class TestHelioraLongitudinalSafety(unittest.TestCase):
  def test_tesla_accel_clip_never_exceeds_panda_limits(self):
    self.assertEqual(clip_accel(-9.0), TESLA_ACCEL_MIN)
    self.assertEqual(clip_accel(4.0), TESLA_ACCEL_MAX)
    self.assertEqual(clip_accel(-3.48), -3.48)
    self.assertEqual(TESLA_ACCEL_MIN, -3.48)
    self.assertEqual(TESLA_ACCEL_MAX, 2.0)

  def test_stopping_distance_increases_with_speed_and_delay(self):
    d50 = stopping_distance(50.0 / 3.6)
    d90 = stopping_distance(90.0 / 3.6)
    self.assertGreater(d90, d50)
    self.assertGreater(d50, 0.0)
    self.assertGreater(stopping_distance(25.0, delay_s=0.3), stopping_distance(25.0, delay_s=0.0))

  def test_high_speed_stalled_gap_can_be_physically_impossible(self):
    # 91 km/h, ~90 m bumper gap: required stop distance at -3.48 m/s^2 exceeds the gap.
    v = 91.0 / 3.6
    self.assertTrue(is_physically_unstoppable(v, 89.8, v_lead=0.0))
    # Same speed with a longer gap is stoppable.
    self.assertFalse(is_physically_unstoppable(v, 120.0, v_lead=0.0))

  def test_overlay_disabled_does_not_change_accel(self):
    lead = LeadCandidate(d_rel=12.0, v_lead=0.0, kind="pedestrian")
    decision = escalate_braking(14.0, -0.4, lead, enabled=False)
    self.assertEqual(decision.a_target, -0.4)
    self.assertFalse(decision.fcw)
    self.assertFalse(decision.emergency)

  def test_emergency_uses_full_tesla_decel_for_close_stationary_lead(self):
    lead = LeadCandidate(d_rel=18.0, v_lead=0.0)
    decision = escalate_braking(20.0, -1.0, lead, enabled=True)
    self.assertTrue(decision.emergency)
    self.assertTrue(decision.fcw)
    self.assertEqual(decision.a_target, TESLA_ACCEL_MIN)

  def test_early_brake_for_crossing_pedestrian(self):
    v = 50.0 / 3.6
    lead = LeadCandidate(d_rel=28.0, v_lead=0.0, kind="pedestrian")
    decision = escalate_braking(v, 0.0, lead, enabled=True)
    self.assertLess(decision.a_target, 0.0)
    self.assertGreaterEqual(decision.a_target, TESLA_ACCEL_MIN)

  def test_stock_profile_kept_when_lead_is_far_and_not_closing(self):
    lead = LeadCandidate(d_rel=80.0, v_lead=22.0)
    decision = escalate_braking(20.0, 0.35, lead, enabled=True)
    self.assertEqual(decision.a_target, 0.35)
    self.assertFalse(decision.emergency)
    safety = HelioraLongitudinalSafety()
    safety.set_enabled(True)
    out = safety.apply_lead(20.0, 0.35, 80.0, 22.0)
    self.assertEqual(out.a_target, 0.35)

  def test_non_emergency_overlay_is_jerk_limited(self):
    safety = HelioraLongitudinalSafety()
    safety.set_enabled(True)
    first = safety.apply_lead(14.0, 0.2, 36.0, 10.0)
    self.assertFalse(first.emergency)
    self.assertGreater(first.a_target, -0.5)
    self.assertGreaterEqual(first.a_target, 0.2 - COMFORT_JERK_LIMIT * 0.05 - 0.02)

  def test_cut_in_lead_two_selected_when_closing_laterally(self):
    lead_one = LeadCandidate(d_rel=60.0, v_lead=30.0, y_rel=0.1)
    lead_two = LeadCandidate(d_rel=22.0, v_lead=24.0, y_rel=2.1)
    self.assertTrue(lead_two_is_cut_in(lead_two, prev_y=3.4, v_ego=28.0))
    chosen = select_controlling_lead(lead_one, lead_two, prev_lead_two_y=3.4, v_ego=28.0)
    self.assertIs(chosen, lead_two)

  def test_adjacent_constant_lead_two_is_not_a_cut_in(self):
    lead_two = LeadCandidate(d_rel=8.0, v_lead=28.0, y_rel=3.3)
    self.assertFalse(lead_two_is_cut_in(lead_two, prev_y=3.3, v_ego=28.0))

  def test_pedestrian_and_cut_in_actor_helpers(self):
    self.assertTrue(actor_is_pedestrian(0.8, 0.7, "pedestrian"))
    self.assertTrue(actor_is_pedestrian(0.8, 0.7, None))
    self.assertFalse(actor_is_pedestrian(4.6, 1.9, "car"))
    self.assertTrue(actor_is_cut_in(2.9, 3.4, 3.65))
    self.assertFalse(actor_is_cut_in(3.3, 3.3, 3.65))

  def test_stateful_helper_respects_enabled_flag(self):
    safety = HelioraLongitudinalSafety()
    safety.set_enabled(False)
    off = safety.apply_lead(18.0, 0.2, 15.0, 0.0, kind="car")
    self.assertEqual(off.a_target, 0.2)
    safety.set_enabled(True)
    on = safety.apply_lead(18.0, 0.2, 15.0, 0.0, kind="car")
    self.assertTrue(on.emergency)
    self.assertLess(on.a_target, 0.2)
    for _ in range(20):
      on = safety.apply_lead(18.0, 0.2, 15.0, 0.0, kind="car")
    self.assertEqual(on.a_target, TESLA_ACCEL_MIN)

  def test_unstoppable_off_path_pedestrian_does_not_force_late_brake(self):
    lead = LeadCandidate(d_rel=12.0, v_lead=0.0, y_rel=2.4, kind="pedestrian")
    decision = escalate_braking(14.0, 0.3, lead, enabled=True)
    self.assertEqual(decision.a_target, 0.3)
    self.assertEqual(decision.reason, "crossing_unstoppable_off_path")

  def test_ttc_and_required_gap_sane(self):
    self.assertEqual(time_to_collision(20.0, 20.0, 10.0), 2.0)
    self.assertGreater(time_to_collision(20.0, 10.0, 12.0), 100.0)
    self.assertGreater(required_gap(25.0, 0.0), required_gap(15.0, 0.0))

  def test_governor_speed_fits_inside_reliable_range(self):
    v = governor_speed_ms(reliable_range_m(night=False, pedestrian=False))
    self.assertLess(stopping_distance(v, delay_s=0.35) + 5.0, reliable_range_m(night=False, pedestrian=False) + 0.2)
    v91 = 91.0 / 3.6
    self.assertGreater(stopping_distance(v91, delay_s=0.35), 94.5)
    self.assertLess(v, v91)

  def test_das_fcw_forces_emergency_brake(self):
    safety = HelioraLongitudinalSafety()
    safety.set_enabled(True)
    safety.das_fcw = True
    decision = safety.apply_lead(20.0, 0.0, None, None)
    self.assertTrue(decision.emergency)
    self.assertLess(decision.a_target, 0.0)
    for _ in range(20):
      decision = safety.apply_lead(20.0, 0.0, None, None)
    self.assertEqual(decision.a_target, TESLA_ACCEL_MIN)

  def test_a_crossing_person_never_gets_less_than_the_stock_command(self):
    safety = HelioraLongitudinalSafety()
    safety.set_enabled(True)
    for _ in range(30):
      safety.apply_lead(11.0, 0.0, None, None)
    decision = safety.apply_lead(11.0, -3.48, 24.0, 0.0, kind="pedestrian", y_rel=2.2)
    self.assertEqual(decision.a_target, TESLA_ACCEL_MIN)


def lead(d, v, y=0.0):
  return SimpleNamespace(present=True, dRel=d, vLead=v, yRel=y)


def track(cls, d, y, v=0.0):
  return {"class": cls, "dRel": d, "yRel": y, "vLead": v, "prob": 0.9}


class TestOnTheCar(unittest.TestCase):
  """apply_radar, which the planner calls."""

  def run_overlay(self, v_ego, stock=0.0, one=None, two=None, tracks=(), frames=20, **kwargs):
    safety = HelioraLongitudinalSafety()
    safety.set_enabled(True)
    none = SimpleNamespace(present=False)
    radar = SimpleNamespace(leadOne=one or none, leadTwo=two or none)
    out = [safety.apply_radar(v_ego, stock, radar, {"available": True, "tracks": list(tracks)}, **kwargs) for _ in range(frames)]
    return [d.a_target for d in out]

  def test_vehicles_beside_us_are_not_leads(self):
    for y in (3.6, 3.0, -2.6):
      self.assertEqual(self.run_overlay(27.0, tracks=[track("vehicle", 20.0, y, 22.0)]), [0.0] * 20, y)

  def test_a_vehicle_half_in_our_lane_is_a_lead(self):
    self.assertLess(self.run_overlay(22.0, tracks=[track("vehicle", 20.0, 1.8, 10.0)])[-1], -2.0)

  def test_the_way_ahead_follows_the_bend(self):
    path = {"path_x": [0.0, 40.0], "path_y": [0.0, 4.0]}  # to the right
    self.assertEqual(self.run_overlay(20.0, tracks=[track("vehicle", 40.0, 0.0)], **path)[-1], 0.0)
    self.assertLess(self.run_overlay(20.0, tracks=[track("vehicle", 40.0, -4.0)], **path)[-1], -1.0)

  def test_an_ordinary_lead_is_left_to_the_stock_plan(self):
    self.assertEqual(self.run_overlay(20.0, stock=-0.7, one=lead(45.0, 14.0)), [-0.7] * 20)

  def test_an_emergency_gets_full_braking_at_once(self):
    self.assertEqual(self.run_overlay(20.0, one=lead(20.0, 8.0))[0], TESLA_ACCEL_MIN)

  def test_tesla_emergency_braking_with_a_moving_car_ahead_is_joined_at_once(self):
    safety = HelioraLongitudinalSafety()
    safety.set_enabled(True)
    safety.das_aeb = True
    radar = SimpleNamespace(leadOne=lead(30.0, 15.0), leadTwo=SimpleNamespace(present=False))
    self.assertEqual(safety.apply_radar(20.0, -0.5, radar).a_target, TESLA_ACCEL_MIN)

  def test_never_brakes_less_than_the_stock_plan(self):
    for stock in (-3.4, -1.0, 0.5):
      for one in (None, lead(12.0, 18.0), lead(30.0, 10.0), lead(80.0, 0.0)):
        self.assertLessEqual(max(self.run_overlay(20.0, stock=stock, one=one)), stock)

  def test_makes_room_for_a_close_cut_in_and_builds_up_gradually(self):
    accels = self.run_overlay(22.0, one=lead(13.0, 20.0, 1.2))
    self.assertLess(accels[-1], -1.5)
    self.assertGreaterEqual(accels[0], -COMFORT_JERK_LIMIT * 0.05 - 1e-6)

  def test_eases_off_for_a_person_at_the_edge_of_the_road(self):
    accels = self.run_overlay(11.0, tracks=[track("pedestrian", 22.0, -3.0)])
    self.assertLess(accels[-1], -1.0)
    self.assertGreater(min(accels), -1.5)
    self.assertEqual(self.run_overlay(11.0, tracks=[track("pedestrian", 60.0, -3.0)])[-1], 0.0)

  def test_nothing_holds_a_standing_car_that_may_go(self):
    self.assertEqual(self.run_overlay(0.0, stock=1.0, one=lead(4.0, 1.0)), [1.0] * 20)

  def test_detector_distances_are_measured_from_the_bumper(self):
    leads = leads_from_object_tracks({"available": True, "tracks": [track("animal", 20.0, 2.0)]})
    self.assertEqual([(c.kind, round(c.d_rel, 2)) for c in leads], [("animal", 18.48)])

  def test_an_ordinary_lead_does_not_hide_a_person(self):
    person = [track("pedestrian", 40.0, 0.0)]
    self.assertLess(self.run_overlay(14.0, one=lead(9.0, 11.0), tracks=person)[-1], -2.0)

  def test_only_known_road_users_are_leads(self):
    self.assertEqual(self.run_overlay(20.0, tracks=[track("debris", 25.0, 0.0)]), [0.0] * 20)

  def test_the_same_car_seen_by_the_detector_is_not_a_second_lead(self):
    self.assertEqual(self.run_overlay(20.0, one=lead(45.0, 18.0), tracks=[track("vehicle", 34.0, 0.0, 17.5)])[-1], 0.0)

  def test_brakes_at_once_when_the_lead_brakes_hard(self):
    def measured(a, d=50.0):
      return [SimpleNamespace(present=True, dRel=d, vLead=27.0, aLeadK=a)]
    self.assertLess(self.run_overlay(30.0, one=lead(50.0, 27.0), measured_leads=measured(-3.5), frames=1)[0], -2.0)
    for name, leads in (("steady lead", measured(0.0)), ("noise", measured(-0.8)), ("far away", measured(-3.5, d=150.0))):
      with self.subTest(name):
        self.assertEqual(self.run_overlay(30.0, one=lead(leads[0].dRel, 27.0), measured_leads=leads, frames=1)[0], 0.0)

  def test_a_stopped_car_that_seems_to_move_slowly(self):
    self.assertLess(self.run_overlay(6.0, one=lead(9.0, 3.0), tracks=[track("vehicle", 10.5, 0.0, 0.8)])[-1], -1.5)
    self.assertEqual(self.run_overlay(6.0, one=lead(9.0, 3.0), tracks=[track("vehicle", 10.5, 0.0, 2.8)])[-1], self.run_overlay(6.0, one=lead(9.0, 3.0))[-1])

  def test_a_rider_towards_us_is_not_a_stopped_car(self):
    """radarState gives both a speed of 0. Only the shrinking distance tells them apart."""
    for v_lead, brakes in ((-7.0, True), (0.0, False)):
      with self.subTest(v_lead=v_lead):
        overlay = HelioraLongitudinalSafety()
        overlay.set_enabled(True)
        rng = np.random.default_rng(1)
        v, gap, out = 7.0, 45.0, 0.0
        while gap > 30.0:
          one = lead(gap + rng.normal(0.0, 0.4), 0.0)
          out = overlay.apply_radar(v, 0.0, SimpleNamespace(leadOne=one, leadTwo=SimpleNamespace(present=False))).a_target
          gap -= (v - v_lead) * 0.05
        self.assertEqual(out < -1.5, brakes, out)

  def test_an_ordinary_stop_behind_a_queue_stays_ordinary(self):
    """From a recorded drive: a stopped car that reads as reversing slowly. Time to collision goes below 2.6 s on every such stop."""
    for v, gap, v_lead in ((7.1, 20.9, -0.8), (5.9, 14.8, -0.7), (4.1, 11.0, -0.5), (2.6, 7.1, -0.2), (1.4, 5.3, -0.3)):
      with self.subTest(v=v):
        self.assertEqual(self.run_overlay(v, one=lead(gap, v_lead), stock=-2.0)[-1], -2.0)
    self.assertLess(self.run_overlay(7.0, one=lead(9.0, 0.0), stock=-2.0)[-1], -3.0, "this one is too close to stop gently")
