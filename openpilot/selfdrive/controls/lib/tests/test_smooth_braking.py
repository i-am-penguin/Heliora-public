import math
import unittest
from types import SimpleNamespace

from openpilot.common.realtime import DT_MDL
from openpilot.selfdrive.controls.lib.smooth_braking import (
  BRAKE_JERK_V, EARLY_BRAKE_JERK, EARLY_BRAKE_MAX, LOST_LEAD_T, RELEASE_JERK, BrakeJerkLimiter, EarlyBrake, StandstillHold, lead_urgency, required_decel,
)


def lead(d, v, a=0.0, present=True):
  return SimpleNamespace(dRel=d, vLead=v, aLeadK=a, present=present)


def simulate_gap(v_ego, a_ego, d, v_lead, a_lead, dt=0.01):
  """Smallest gap when both cars brake at a constant rate until the ego has matched the lead."""
  smallest = d
  while v_ego > v_lead or a_lead < 0.0 < v_lead:
    v_ego = max(0.0, v_ego - a_ego * dt)
    v_lead = max(0.0, v_lead + a_lead * dt)
    d += (v_lead - v_ego) * dt
    smallest = min(smallest, d)
  return smallest


class TestRequiredDecel(unittest.TestCase):
  def test_it_is_enough_and_not_wasteful(self):
    for v_ego, d, v_lead, a_lead in ((20, 40, 20, -3), (30, 60, 25, -2), (25, 90, 0, 0), (33, 70, 20, 0), (15, 30, 15, -6), (20, 25, 18, -1)):
      with self.subTest(v_ego=v_ego, d=d, v_lead=v_lead, a_lead=a_lead):
        a = required_decel(v_ego, d, v_lead, a_lead, margin=4.0)
        smallest = simulate_gap(v_ego, a, d, v_lead, a_lead)
        self.assertGreater(smallest, 3.7)
        self.assertLess(smallest, 4.3 + (v_ego - v_lead) * 0.3)  # only the reaction allowance is left over

  def test_no_braking_behind_a_lead_that_is_not_closing(self):
    self.assertEqual(required_decel(20, 30, 20, 0.0, 4.0), 0.0)
    self.assertEqual(required_decel(20, 30, 25, 1.0, 4.0), 0.0)


class TestUrgency(unittest.TestCase):
  def test_emergencies_are_unlimited(self):
    self.assertEqual(lead_urgency(20, [lead(30, 0)]), math.inf)  # 1.5 s to contact
    self.assertEqual(lead_urgency(20, [lead(15, 19, -3)]), math.inf)  # close behind a braking car
    self.assertEqual(lead_urgency(20, [lead(3, 19)]), math.inf)  # inside the contact margin

  def test_normal_following_is_not_urgent(self):
    self.assertEqual(lead_urgency(25, []), 0.0)
    self.assertLess(lead_urgency(25, [lead(42, 25, -0.2)]), 1.0)

  def test_worst_lead_wins(self):
    self.assertEqual(lead_urgency(20, [lead(80, 20), lead(30, 0)]), math.inf)


class TestBrakeJerkLimiter(unittest.TestCase):
  def setUp(self):
    self.limiter = BrakeJerkLimiter()

  def test_emergency_gets_full_braking_in_one_frame(self):
    self.assertEqual(self.limiter.update(-3.48, 1.5, 30.0, math.inf), -3.48)

  def test_comfort_onset_is_capped(self):
    a = self.limiter.update(-2.0, 0.0, 30.0, 1.0)
    self.assertAlmostEqual(a, -BRAKE_JERK_V[-1] * DT_MDL)

  def test_cap_only_widens_with_urgency(self):
    steps = [self.limiter.update(-3.48, 0.0, 30.0, u / 10) for u in range(40)]
    self.assertEqual(steps, sorted(steps, reverse=True))
    self.assertEqual(steps[-1], -3.48)

  def test_release_does_not_step(self):
    a, prev = -2.0, -2.0
    for _ in range(60):
      a = self.limiter.update(1.5, prev, 10.0, 0.0)
      self.assertLessEqual(a - prev, RELEASE_JERK * DT_MDL + 1e-9)
      prev = a
    self.assertEqual(a, 1.5)

  def test_never_brakes_more_than_asked(self):
    for prev in (-3.0, -1.0, 0.0, 1.0):
      for target in (-3.0, -1.0, 0.0, 1.0):
        out = self.limiter.update(target, prev, 20.0, 1.0)
        self.assertTrue(min(target, prev) <= out <= max(target, prev))


class TestEarlyBrake(unittest.TestCase):
  def run_early(self, leads, v=25.0, a_prev=0.0, t=3.0):
    early, out = EarlyBrake(), []
    for _ in range(int(t / DT_MDL)):
      out.append(early.update(v, leads, a_prev))
    return out

  def test_ramps_gently_for_a_slowing_lead(self):
    out = [a for a in self.run_early([lead(42, 21, -2.0)]) if a != math.inf]
    self.assertLess(out[-1], -1.0)
    self.assertGreaterEqual(out[-1], -EARLY_BRAKE_MAX)
    for a, b in zip([0.0] + out, out, strict=False):
      self.assertLessEqual(abs(a - b), EARLY_BRAKE_JERK * DT_MDL + 1e-9)

  def test_eases_off_the_gas_without_a_step(self):
    first = next(a for a in self.run_early([lead(42, 21, -2.0)], a_prev=1.0) if a != math.inf)
    self.assertGreater(first, 0.9)

  def test_stays_out_of_the_way(self):
    for name, v, leads in (("no lead", 25.0, []), ("steady lead", 25.0, [lead(42, 25, -0.2)]),
                           ("braking but pulling away", 20.0, [lead(60, 26, -3.0)]), ("stop-and-go", 4.0, [lead(12, 2, -1.0)])):
      with self.subTest(name):
        self.assertTrue(all(a == math.inf for a in self.run_early(leads, v)))

  def test_highway_matches_a_braking_lead_before_closing_in(self):
    out = self.run_early([lead(60, 33, -1.8)], v=34.0)
    self.assertLess(out[-1], -1.7)  # -1.4 without the highway margin
    self.assertGreaterEqual(out[-1], -EARLY_BRAKE_MAX)

  def test_keeps_braking_for_a_moment_when_a_braking_lead_vanishes(self):
    early = EarlyBrake()
    for _ in range(60):
      before = early.update(30.0, [lead(50, 28, -2.0)], 0.0)
    for _ in range(int(LOST_LEAD_T / DT_MDL) - 1):
      self.assertAlmostEqual(early.update(30.0, [], before), before, delta=0.1)
    out = [early.update(30.0, [], before) for _ in range(60)]
    self.assertEqual(out[-1], math.inf)

  def test_no_braking_when_a_steady_lead_vanishes(self):
    early = EarlyBrake()
    for _ in range(60):
      early.update(30.0, [lead(50, 30, 0.0)], 0.0)
    self.assertTrue(all(early.update(30.0, [], 0.0) == math.inf for _ in range(40)))


class TestStandstillHold(unittest.TestCase):
  def released_after(self, lead_now):
    hold = StandstillHold()
    hold.update(True, True, lead(4, 0))
    return next(n for n in range(1, 40) if not hold.update(False, True, lead_now))

  def test_noise_does_not_release_the_brakes(self):
    hold = StandstillHold()
    self.assertTrue(hold.update(True, True, lead(4, 0)))
    for _ in range(5):
      for _ in range(3):
        self.assertTrue(hold.update(False, True, lead(4, 0.2)))
      self.assertTrue(hold.update(True, True, lead(4, 0.1)))

  def test_starts_quickly_when_the_lead_leaves(self):
    for lead_now in (lead(5, 0.8), lead(5, 0, present=False), None):
      self.assertEqual(self.released_after(lead_now), 2)

  def test_steady_go_releases_within_half_a_second(self):
    self.assertEqual(self.released_after(lead(9, 0)), 10)

  def test_does_not_hold_a_moving_car(self):
    hold = StandstillHold()
    hold.update(True, False, lead(4, 0))
    self.assertFalse(hold.update(False, False, lead(4, 0)))


if __name__ == "__main__":
  unittest.main()
