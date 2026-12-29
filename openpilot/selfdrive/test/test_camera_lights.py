"""Red lights: the driving model and Tesla stop the car, the camera classifier does not."""
from openpilot.common.parameterized import parameterized
from openpilot.common.realtime import DT_MDL
from openpilot.common.test import OpenpilotTestCase
from openpilot.selfdrive.heliora.fsd_parity import TL_GREEN, TL_RED
from openpilot.selfdrive.test.driving_chain import KPH, LIGHTD_STEPS, Drive, set_params, wait_for_param, write_camera


class TestLights(OpenpilotTestCase):
  @parameterized.expand([(50, TL_RED, False), (100, TL_RED, False), (50, 0, True)])
  def test_camera_classifier_never_brakes(self, kph, light, stop_sign):
    set_params(HelioraVisionLights=True)
    drive = Drive(kph).run(8, lambda i: write_camera(light, stop_sign) if i % LIGHTD_STEPS == 0 else None)
    assert drive.hardest > -0.1
    assert min(drive.speeds) > (kph - 1) * KPH

  @parameterized.expand([(50, 60.0), (80, 120.0), (100, 190.0)])
  def test_stops_for_a_red_light_only_the_driving_model_sees(self, kph, line):
    drive = Drive(kph)
    needed = -drive.v ** 2 / (2 * (line - 3.0))
    drive.run(40, lambda _: {"model_accel": -drive.v ** 2 / (2 * max(line - 3.0 - drive.x, 1.0))})
    assert drive.v < 0.3
    assert line - 6.0 < drive.x < line + 1.0
    assert drive.hardest > needed - 0.7

  def test_frozen_tesla_stop_line_is_dropped(self):
    set_params(HelioraDASTrafficLight=TL_RED, HelioraDASStopLineM=60.0)
    drive = Drive(100).run(20)
    assert min(drive.speeds) > 50 * KPH
    assert drive.v > 99 * KPH

  def test_waiting_at_a_red_light_is_not_a_frozen_stop_line(self):
    set_params(HelioraDASTrafficLight=TL_RED, HelioraDASStopLineM=4.0)
    assert Drive(0, cruise_kph=50).run(30).x < 0.5

  def test_stop_is_held_through_a_one_frame_release(self):
    drive = Drive(0, cruise_kph=50).run(2, model_accel=0.0)
    assert drive.planner.output_should_stop
    drive.step(model_accel=1.0)
    assert drive.planner.output_should_stop
    drive.step(model_accel=1.0)
    assert not drive.planner.output_should_stop


class TestGreenLightChime(OpenpilotTestCase):
  @staticmethod
  def chimes(drive, seconds, **kwargs):
    count = 0
    for _ in range(round(seconds / DT_MDL)):
      drive.step(**kwargs)
      count += drive.planner.fsd.last_outputs.green_chime
    return count

  def wait_at_red(self):
    drive = Drive(0, cruise_kph=50)
    drive.engaged = False
    drive.v = 0.5
    drive.run(0.2)
    drive.v = drive.a = 0.0
    assert self.chimes(drive, 4, model_go=False) == 0
    return drive

  def test_chimes_once_when_the_model_wants_to_go(self):
    drive = self.wait_at_red()
    assert self.chimes(drive, 0.2, model_go=True) == 0
    assert self.chimes(drive, 5, model_go=True) == 1
    assert wait_for_param("HelioraFSDGreenChimeNow", True)

  def test_no_chime_while_engaged(self):
    drive = self.wait_at_red()
    assert self.chimes(drive, 3, model_go=True, cc_enabled=True) == 0

  def test_tesla_and_the_model_chime_only_once(self):
    drive = self.wait_at_red()
    set_params(HelioraDASTrafficLight=TL_RED, HelioraDASStopLineM=4.0)
    self.chimes(drive, 0.5, model_go=False)
    set_params(HelioraDASTrafficLight=TL_GREEN)
    assert self.chimes(drive, 5, model_go=True) == 1
