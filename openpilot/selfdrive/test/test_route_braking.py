"""Exits, forks, turns and speed limits are planned, so braking for them stays comfortable."""
from openpilot.common.parameterized import parameterized
from openpilot.common.test import OpenpilotTestCase
from openpilot.selfdrive.heliora.fsd_parity import CAP_BRAKE, FSDInputs, FSDPlanner
from openpilot.selfdrive.test.driving_chain import Drive, set_params


class TestRouteBraking(OpenpilotTestCase):
  @parameterized.expand([
    (120, "off ramp", "slight right", 600.0), (100, "off ramp", "slight right", 400.0),
    (100, "fork", "slight left", 300.0),
    (60, "turn", "right", 300.0), (60, "turn", "left", 300.0), (80, "roundabout", "right", 300.0), (50, "turn", "uturn", 200.0),
  ])
  def test_route_never_asks_for_more_than_comfort_braking(self, kph, kind, modifier, distance):
    drive = Drive(kph)
    drive.run(30, lambda _: {"nav": (kind, modifier, distance - drive.x)} if drive.x < distance else None)
    assert drive.hardest >= -CAP_BRAKE - 0.01, drive.hardest

  def test_turn_is_slow_enough_at_the_corner(self):
    drive = Drive(60)
    while drive.x < 299 and drive.t < 60:
      drive.step(nav=("turn", "right", 300.0 - drive.x))
    assert drive.v < 25 / 3.6

  def test_lower_speed_limit_is_reached_gently(self):
    set_params(HelioraUAEFusedLimitKph=60)
    drive = Drive(120).run(20)
    assert -CAP_BRAKE - 0.01 <= drive.hardest < -0.5
    assert drive.v < 63 / 3.6

  def test_hazard_may_brake_harder(self):
    planner = FSDPlanner()
    hazard = FSDInputs(v_ego=30.0, long_active=True, lat_active=True, gear_drive=True, debris_in_path=True)
    assert min(planner.update(hazard).a_target for _ in range(40)) < -CAP_BRAKE - 0.5
