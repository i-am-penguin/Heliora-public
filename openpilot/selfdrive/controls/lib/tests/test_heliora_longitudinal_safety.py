"""Unit tests for Heliora longitudinal safety overlay."""
from __future__ import annotations

import unittest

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
