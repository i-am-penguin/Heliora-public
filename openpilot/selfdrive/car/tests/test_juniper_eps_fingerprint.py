"""2026 Model Y Juniper EPS firmware must fingerprint as TESLA_MODEL_Y."""
import unittest

from opendbc.car.structs import CarParams
from opendbc.car.tesla.fingerprints import FW_VERSIONS
from opendbc.car.tesla.values import CAR

JUNIPER_EPS = b"TeMYG4_Main_0.0.0 (92),Y4OC003.11.2"


class TestJuniperEpsFingerprint(unittest.TestCase):
  def test_exact_eps_fw_is_listed_for_model_y(self):
    eps = FW_VERSIONS[CAR.TESLA_MODEL_Y][(CarParams.Ecu.eps, 0x730, None)]
    self.assertIn(JUNIPER_EPS, eps)

  def test_exact_eps_fw_is_not_only_on_model_3(self):
    eps3 = FW_VERSIONS[CAR.TESLA_MODEL_3].get((CarParams.Ecu.eps, 0x730, None), [])
    self.assertNotIn(JUNIPER_EPS, eps3)


if __name__ == "__main__":
  unittest.main()
