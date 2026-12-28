"""Taking over from, and engaging again after, the stop for an unresponsive driver."""
from openpilot.common.parameterized import parameterized
from openpilot.common.test import OpenpilotTestCase
from openpilot.selfdrive.test.driving_chain import Drive


class TestTakeover(OpenpilotTestCase):
  def test_attentive_again_resumes(self):
    drive = Drive(80).run(3, unresponsive=True)
    slowed = drive.v
    drive.run(1.0)
    assert drive.accels[-1] < -1.0, "one glance is not enough"
    drive.run(15)
    assert slowed < 70 / 3.6 and drive.v > 79 / 3.6

  @parameterized.expand([("gasPressed",), ("brakePressed",)])
  def test_pedal_ends_the_slowdown_at_once(self, pedal):
    drive = Drive(80).run(3, unresponsive=True)
    drive.run(0.2, **{pedal: True})
    drive.run(1.0)
    assert drive.accels[-1] > -0.5

  def test_engaging_again_does_not_resume_the_stop(self):
    drive = Drive(80).run(3, unresponsive=True)
    drive.engaged = False
    drive.run(0.5)
    drive.engaged = True
    n = len(drive.accels)
    drive.run(2.0)
    assert min(drive.accels[n:]) > -0.5
