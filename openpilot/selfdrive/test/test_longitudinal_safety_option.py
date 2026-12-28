"""The stock braking maneuvers with HelioraLongitudinalSafety on, through the function the car uses."""
import itertools

from openpilot.common.parameterized import parameterized
from openpilot.common.realtime import DT_MDL
from openpilot.common.test import OpenpilotTestCase
from openpilot.selfdrive.controls.lib.longitudinal_mpc_lib.long_mpc import get_T_FOLLOW
from openpilot.selfdrive.controls.tests.test_following_distance import desired_follow_distance, run_following_distance_simulation
from openpilot.selfdrive.test.driving_chain import Drive, pedestrian, set_params
from openpilot.selfdrive.test.longitudinal_maneuvers.test_longitudinal import create_adv_maneuvers


class TestLongitudinalSafety(OpenpilotTestCase):
  def setup_method(self):
    set_params(HelioraLongitudinalSafety=True)

  def test_dead_detector_does_not_leave_a_pedestrian_behind(self):
    drive = Drive(50).run(3, lambda i: {"tracks": pedestrian(30.0), "tracks_age": 1.0 + i * DT_MDL})
    assert drive.hardest > -0.1

  def test_never_brakes_less_than_the_stock_plan(self):
    def drive_with(enabled):
      set_params(HelioraLongitudinalSafety=enabled)
      return Drive(60).run(3, model_accel=-3.4)
    stock, overlay = drive_with(False), drive_with(True)
    assert overlay.x <= stock.x + 0.01

  # The stock maneuvers, on the function the car uses
  @parameterized.expand(create_adv_maneuvers({"personality": 1}), ids=lambda m: m.title)
  def test_stock_maneuvers(self, maneuver):
    valid, _ = maneuver.evaluate()
    assert valid

  @parameterized.expand(list(itertools.product((0, 1, 2), (0.0, 10.0, 35.0))))
  def test_keeps_the_stock_following_distance(self, personality, v_lead):
    wanted = desired_follow_distance(v_lead, v_lead, get_T_FOLLOW(personality))
    distance = run_following_distance_simulation(v_lead, personality=personality)
    assert abs(distance - wanted) < 0.2 * wanted + (0.5 if v_lead > 0.0 else 1.15)
