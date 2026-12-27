"""Unit tests for Heliora longitudinal safety overlay."""
from __future__ import annotations

from openpilot.selfdrive.controls.lib.heliora_longitudinal_safety import (
  TESLA_ACCEL_MAX,
  TESLA_ACCEL_MIN,
  HelioraLongitudinalSafety,
  LeadCandidate,
  actor_is_cut_in,
  actor_is_pedestrian,
  clip_accel,
  escalate_braking,
  is_physically_unstoppable,
  lead_two_is_cut_in,
  required_gap,
  select_controlling_lead,
  stopping_distance,
  time_to_collision,
)


def test_tesla_accel_clip_never_exceeds_panda_limits():
  assert clip_accel(-9.0) == TESLA_ACCEL_MIN
  assert clip_accel(4.0) == TESLA_ACCEL_MAX
  assert clip_accel(-3.48) == -3.48
  assert TESLA_ACCEL_MIN == -3.48
  assert TESLA_ACCEL_MAX == 2.0


def test_stopping_distance_increases_with_speed_and_delay():
  d50 = stopping_distance(50.0 / 3.6)
  d90 = stopping_distance(90.0 / 3.6)
  assert d90 > d50 > 0.0
  assert stopping_distance(25.0, delay_s=0.3) > stopping_distance(25.0, delay_s=0.0)


def test_high_speed_stalled_gap_can_be_physically_impossible():
  # 91 km/h, ~90 m bumper gap: required stop distance at -3.48 m/s^2 exceeds the gap.
  v = 91.0 / 3.6
  assert is_physically_unstoppable(v, 89.8, v_lead=0.0)
  # Same speed with a longer gap is stoppable.
  assert not is_physically_unstoppable(v, 120.0, v_lead=0.0)


def test_overlay_disabled_does_not_change_accel():
  lead = LeadCandidate(d_rel=12.0, v_lead=0.0, kind="pedestrian")
  decision = escalate_braking(14.0, -0.4, lead, enabled=False)
  assert decision.a_target == -0.4
  assert decision.fcw is False
  assert decision.emergency is False


def test_emergency_uses_full_tesla_decel_for_close_stationary_lead():
  lead = LeadCandidate(d_rel=18.0, v_lead=0.0)
  decision = escalate_braking(20.0, -1.0, lead, enabled=True)
  assert decision.emergency is True
  assert decision.fcw is True
  assert decision.a_target == TESLA_ACCEL_MIN


def test_early_brake_for_crossing_pedestrian():
  v = 50.0 / 3.6
  lead = LeadCandidate(d_rel=55.0, v_lead=0.0, kind="pedestrian")
  decision = escalate_braking(v, 0.0, lead, enabled=True)
  assert decision.a_target <= -2.5
  assert decision.a_target >= TESLA_ACCEL_MIN


def test_cut_in_lead_two_selected_when_closing_laterally():
  lead_one = LeadCandidate(d_rel=60.0, v_lead=30.0, y_rel=0.1)
  lead_two = LeadCandidate(d_rel=22.0, v_lead=24.0, y_rel=2.1)
  assert lead_two_is_cut_in(lead_two, prev_y=3.4, v_ego=28.0)
  chosen = select_controlling_lead(lead_one, lead_two, prev_lead_two_y=3.4, v_ego=28.0)
  assert chosen is lead_two


def test_adjacent_constant_lead_two_is_not_a_cut_in():
  lead_two = LeadCandidate(d_rel=8.0, v_lead=28.0, y_rel=3.3)
  assert not lead_two_is_cut_in(lead_two, prev_y=3.3, v_ego=28.0)


def test_pedestrian_and_cut_in_actor_helpers():
  assert actor_is_pedestrian(0.8, 0.7, "pedestrian")
  assert actor_is_pedestrian(0.8, 0.7, None)
  assert not actor_is_pedestrian(4.6, 1.9, "car")
  assert actor_is_cut_in(2.9, 3.4, 3.65)
  assert not actor_is_cut_in(3.3, 3.3, 3.65)


def test_stateful_helper_respects_enabled_flag():
  safety = HelioraLongitudinalSafety()
  safety.set_enabled(False)
  off = safety.apply_lead(18.0, 0.2, 15.0, 0.0, kind="car")
  assert off.a_target == 0.2
  safety.set_enabled(True)
  on = safety.apply_lead(18.0, 0.2, 15.0, 0.0, kind="car")
  assert on.a_target == TESLA_ACCEL_MIN
  assert on.emergency


def test_unstoppable_off_path_pedestrian_does_not_force_late_brake():
  lead = LeadCandidate(d_rel=12.0, v_lead=0.0, y_rel=2.4, kind="pedestrian")
  decision = escalate_braking(14.0, 0.3, lead, enabled=True)
  assert decision.a_target == 0.3
  assert decision.reason == "crossing_unstoppable_off_path"


def test_ttc_and_required_gap_sane():
  assert time_to_collision(20.0, 20.0, 10.0) == 2.0
  assert time_to_collision(20.0, 10.0, 12.0) > 100.0
  assert required_gap(25.0, 0.0) > required_gap(15.0, 0.0)
