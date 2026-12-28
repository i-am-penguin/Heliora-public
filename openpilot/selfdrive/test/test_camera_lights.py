"""Traffic lights with false, frozen or missing readings."""
from openpilot.common.parameterized import parameterized
from openpilot.common.test import OpenpilotTestCase
from openpilot.selfdrive.heliora.fsd_parity import CAMERA_STOP_BRAKE, TL_GREEN, TL_NONE, TL_RED
from openpilot.selfdrive.test.driving_chain import LIGHTD_STEPS, Drive, set_params, write_camera


class TestLights(OpenpilotTestCase):
  @staticmethod
  def camera(readings):
    """One lightd write every 0.2 s from readings, then the last one keeps coming."""
    def each(i):
      if i % LIGHTD_STEPS == 0:
        write_camera(readings[min(i // LIGHTD_STEPS, len(readings) - 1)])
    return each

  @parameterized.expand([([TL_RED, TL_NONE],), ([TL_RED, TL_RED, TL_NONE],), ([TL_RED, TL_NONE, TL_NONE, TL_RED, TL_NONE, TL_NONE],)])
  def test_false_camera_red_does_not_brake(self, readings):
    drive = Drive(100).run(8, self.camera([TL_NONE, *readings]))
    assert drive.hardest > -0.1
    assert min(drive.speeds) > 99 / 3.6

  @parameterized.expand([(50,), (80,), (100,)])
  def test_steady_camera_red_stops_firmly_but_not_at_full_force(self, kph):
    drive = Drive(kph).run(18, self.camera([TL_RED]))
    assert drive.v == 0.0
    assert -CAMERA_STOP_BRAKE - 0.01 <= drive.hardest < -1.5

  @parameterized.expand([(50, 60.0), (60, 75.0), (70, 90.0), (80, 110.0)])
  def test_camera_red_stops_where_the_model_plans_to(self, kph, stop):
    drive = Drive(kph)
    camera = self.camera([TL_RED])

    def each(i):
      camera(i)
      return {"model_stop_m": max(0.0, stop - drive.x)}
    drive.run(30, each)
    assert drive.v == 0.0
    assert stop - 12.0 < drive.x < stop + 1.0, drive.x

  def test_light_detector_dying_on_red_releases_the_brake(self):
    drive = Drive(100)
    camera = self.camera([TL_RED])
    drive.run(1.0, camera)
    assert drive.accels[-1] < -0.5
    drive.run(20)
    assert drive.v > 99 / 3.6
    assert min(drive.speeds) > 50 / 3.6

  def test_red_left_by_a_dead_detector_is_never_used(self):
    write_camera(TL_RED)
    assert Drive(100).run(5).hardest > -0.1

  def test_missing_camera_params_do_nothing(self):
    assert Drive(100).run(3).hardest > -0.1

  def test_green_after_camera_red_drives_on(self):
    drive = Drive(50).run(3, self.camera([TL_RED]))
    slow = drive.v
    drive.run(10, self.camera([TL_GREEN]))
    assert slow < 45 / 3.6 < drive.v

  def test_frozen_tesla_stop_line_is_dropped(self):
    set_params(HelioraDASTrafficLight=TL_RED, HelioraDASStopLineM=60.0)
    drive = Drive(100).run(20)
    assert min(drive.speeds) > 50 / 3.6
    assert drive.v > 99 / 3.6

  def test_waiting_at_a_red_light_is_not_a_frozen_stop_line(self):
    set_params(HelioraDASTrafficLight=TL_RED, HelioraDASStopLineM=4.0)
    assert Drive(0, cruise_kph=50).run(30).x < 0.5
