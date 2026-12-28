import unittest
from types import SimpleNamespace

import numpy as np

from openpilot.common.realtime import DT_MDL
from openpilot.selfdrive.controls.lib.lead_check import LeadAccelCheck


def lead(d, v, a, v_ego=20.0, present=True, radar=False):
  return SimpleNamespace(dRel=d, yRel=0.0, vRel=v - v_ego, vLead=v, aLeadK=a, present=present, radar=radar)


def follow(check, seconds, d, v, a_real, a_predicted, noise=0.0, rng=None):
  out = []
  for _ in range(int(seconds / DT_MDL)):
    v = max(0.0, v + a_real * DT_MDL)
    d += (v - 20.0) * DT_MDL
    out.append(check.update(lead(d, v + (rng.normal(0.0, noise) if rng else 0.0), a_predicted)))
  return out


class TestLeadAccelCheck(unittest.TestCase):
  def test_corrects_a_braking_lead_that_is_predicted_to_drive_on(self):
    out = follow(LeadAccelCheck(), 2.0, 60.0, 20.0, -2.0, 0.0)
    self.assertGreater(out[-1], 1.2)
    self.assertLess(out[-1], 2.0)
    self.assertGreater(out[int(1.0 / DT_MDL)], 0.6)

  def test_corrects_a_slow_lead_that_is_predicted_to_speed_up(self):
    self.assertGreater(follow(LeadAccelCheck(), 1.5, 80.0, 5.0, 0.0, 4.0)[-1], 3.0)

  def test_leaves_a_right_or_careful_prediction_alone(self):
    for a_real, a_predicted in ((0.0, 0.0), (-2.0, -2.0), (0.0, -1.0), (1.0, 0.5)):
      with self.subTest(a_real=a_real, a_predicted=a_predicted):
        self.assertEqual(max(follow(LeadAccelCheck(), 3.0, 60.0, 20.0, a_real, a_predicted)), 0.0)

  def test_speed_noise_of_a_steady_lead_hardly_matters(self):
    out = follow(LeadAccelCheck(), 30.0, 60.0, 20.0, 0.0, 0.0, 0.3, np.random.default_rng(1))
    self.assertLess(np.mean(out), 0.1)
    self.assertLess(max(out), 0.6)

  def test_another_vehicle_starts_afresh(self):
    check = LeadAccelCheck()
    follow(check, 2.0, 80.0, 20.0, -3.0, 0.0)
    self.assertEqual(check.update(lead(25.0, 20.0, 0.0)), 0.0)

  def test_survives_a_short_gap_and_forgets_after_a_long_one(self):
    check = LeadAccelCheck()
    before = follow(check, 2.0, 60.0, 20.0, -2.0, 0.0)[-1]
    gone = [check.update(lead(0.0, 0.0, 0.0, present=False)) for _ in range(15)]
    self.assertEqual(gone[5], before)
    self.assertEqual(gone[-1], 0.0)

  def test_radar_leads_are_measured_already(self):
    self.assertEqual(LeadAccelCheck().update(lead(30.0, 15.0, 2.0, radar=True)), 0.0)


if __name__ == "__main__":
  unittest.main()
