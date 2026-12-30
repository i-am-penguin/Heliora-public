"""Checks what the car is told to do for a given sensor input, across the daemons."""
import math

import numpy as np

from opendbc.can import CANPacker
from opendbc.car import Bus
from opendbc.car.structs import car
from opendbc.car.tesla.carstate import CarState
from opendbc.car.tesla.interface import CarInterface
from openpilot.cereal import log
from openpilot.common.parameterized import parameterized
from openpilot.common.realtime import DT_CTRL
from openpilot.common.test import OpenpilotTestCase
from openpilot.selfdrive.car.card import Car
from openpilot.selfdrive.controls.controlsd import Controls
from openpilot.selfdrive.controls.lib.desire_helper import DesireHelper
from openpilot.selfdrive.controls.lib.drive_helpers import MAX_LATERAL_JERK
from openpilot.selfdrive.heliora.fsd_parity import TL_RED
from openpilot.selfdrive.selfdrived.selfdrived import SelfdriveD
from openpilot.selfdrive.test.driving_chain import Drive, FakeSM, car_params, pedestrian, set_params, wait_for_param

EventName = log.OnroadEvent.EventName
LaneChangeState = log.LaneChangeState
LaneChangeDirection = log.LaneChangeDirection


class TestPlanner(OpenpilotTestCase):
  def test_tesla_red_light_stops_before_the_line(self):
    drive = Drive(60)
    line = 90.0

    def each(_):
      set_params(HelioraDASTrafficLight=TL_RED, HelioraDASStopLineM=round((line - drive.x) * 2) / 2)
    drive.run(16, each)
    assert drive.v == 0.0
    assert line - 8.0 < drive.x < line

  def test_unresponsive_driver_slows_the_car_to_a_stop(self):
    drive = Drive(60).run(20, unresponsive=True)
    assert drive.v == 0.0
    assert drive.hardest >= -2.0

  def test_pedestrian_only_the_detector_sees(self):
    set_params(HelioraLongitudinalSafety=True)
    drive = Drive(50)
    drive.run(8, lambda _: {"tracks": pedestrian(max(0.5, 45.0 - drive.x))})
    assert drive.v == 0.0
    assert drive.x < 43.0

  def test_tesla_emergency_braking_is_joined(self):
    set_params(HelioraLongitudinalSafety=True)
    drive = Drive(70).run(0.1)
    drive.run(0.1, stockAeb=True)
    self.assertAlmostEqual(drive.accels[-1], -3.48, places=2)

  @parameterized.expand([(math.nan,), (math.inf,), (-math.inf,)])
  def test_bad_model_numbers_are_not_followed(self, bad):
    drive = Drive(60).run(1)
    for _ in range(4):
      assert math.isfinite(drive.step(model_accel=bad))
    drive.run(3)
    assert drive.v > 55 / 3.6


class TestControls(OpenpilotTestCase):
  def setup_method(self):
    CP = car_params()
    set_params(CarParams=CP.to_bytes())
    self.controls = Controls()

  def state_control(self, v_ego=25.0, accel=0.0, curvature=0.0, events=()):
    sm = FakeSM(carState=car.CarState(vEgo=v_ego, vCruise=100.0), longitudinalPlan=log.LongitudinalPlan(aTarget=accel),
                modelV2=log.ModelDataV2(action={"desiredCurvature": curvature}),
                selfdriveState=log.SelfdriveState(enabled=True, active=True), onroadEvents=list(events),
                vehicleParameters=log.VehicleParameters(steerRatio=12.0, stiffnessFactor=1.0))
    self.controls.sm = sm
    return self.controls.state_control()[0]

  def test_planned_braking_reaches_the_command(self):
    for _ in range(5):
      CC = self.state_control(accel=-2.0)
    assert CC.longActive and CC.latActive
    assert CC.actuators.accel < -1.5

  def test_gas_pedal_overrides_braking(self):
    CC = self.state_control(accel=-3.0, events=[log.OnroadEvent(name=EventName.gasPressedOverride, overrideLongitudinal=True)])
    assert CC.latActive and not CC.longActive
    assert CC.actuators.accel == 0.0

  @parameterized.expand([(math.nan,), (math.inf,), (-math.inf,)])
  def test_bad_numbers_never_reach_the_car(self, bad):
    with np.errstate(invalid="ignore"):  # numpy warns about inf * 0 before the check removes it
      CC = self.state_control(accel=bad, curvature=bad)
    for field in ("accel", "curvature", "steeringAngleDeg", "torque"):
      assert math.isfinite(getattr(CC.actuators, field)), field

  def test_steering_cannot_jump(self):
    v = 25.0
    before = self.state_control(v_ego=v).actuators.curvature
    for _ in range(20):
      now = self.state_control(v_ego=v, curvature=0.01).actuators.curvature
      assert abs(now - before) <= MAX_LATERAL_JERK / v ** 2 * DT_CTRL + 1e-9
      before = now
    assert now > 0.0


class TestLaneChange(OpenpilotTestCase):
  @parameterized.expand([("left",), ("right",)])
  def test_occupied_side_blocks_and_aborts(self, side):
    change = log.Desire.laneChangeLeft if side == "left" else log.Desire.laneChangeRight
    helper = DesireHelper()

    def desires(occupied):
      cs = car.CarState(vEgo=25.0, leftBlinker=side == "left", rightBlinker=side == "right",
                        leftBlindspot=occupied and side == "left", rightBlindspot=occupied and side == "right")
      seen = []
      for _ in range(5):
        helper.update(cs, True, 1.0, auto_lane_change_dir=side)
        seen.append(helper.desire)
      return seen
    assert desires(occupied=True) == [log.Desire.none] * 5
    assert change in desires(occupied=False)
    assert desires(occupied=True) == [log.Desire.none] * 5

  @parameterized.expand([("left", True), ("left", False), ("right", True), ("right", False)])
  def test_driver_is_told_the_side_is_occupied(self, side, occupied):
    selfdrived = SelfdriveD(car_params())
    selfdrived.initialized = True
    model = log.ModelDataV2(meta={"laneChangeState": LaneChangeState.preLaneChange, "laneChangeDirection": getattr(LaneChangeDirection, side)})
    selfdrived.sm = FakeSM(modelV2=model)
    selfdrived.update_events(car.CarState(vEgo=25.0, leftBlindspot=occupied and side == "left", rightBlindspot=occupied and side == "right"))
    assert (EventName.laneChangeBlocked in selfdrived.events.names) == occupied


class TestTeslaInput(OpenpilotTestCase):
  def test_light_and_warnings_from_can_reach_the_planner(self):
    CP = car_params()
    CI = CarInterface(CP)
    card = Car(CI, CarInterface.RadarInterface(CP))
    packer = CANPacker("tesla_model3_party")
    frames = [packer.make_can_msg("DAS_road", 2, {"DAS_trafficLightColor": TL_RED, "DAS_stopLineDist": 42}),
              packer.make_can_msg("DAS_status", 2, {"DAS_forwardCollisionWarning": 1, "DAS_blindSpotRearLeft": 1}),
              packer.make_can_msg("DAS_control", 2, {"DAS_aebEvent": 1})]
    for i in range(3):
      CS = CI.update([(int(i * 1e7), frames)])
      card.publish_fsd_can()
    assert Bus.party in CI.can_parsers
    assert CS.leftBlindspot and not CS.rightBlindspot and CS.stockAeb
    assert wait_for_param("HelioraDASTrafficLight", TL_RED) == TL_RED
    assert wait_for_param("HelioraDASStopLineM", 42.0) == 42.0
    assert wait_for_param("HelioraDASFcw", True) is True

  @parameterized.expand([("dry", 0, 177, False), ("one_wipe", 0, 65, False), ("rain", 8, 177, True), ("unavailable", 15, 177, False)])
  def test_only_moving_wipers_mean_rain(self, _, speed, setting, rain):
    """UI_warning.wiperSettings reads 177 in dry weather on the real car, which used to cap the speed at 80 km/h on every drive."""
    CI = CarInterface(car_params())
    assert isinstance(CI.CS, CarState)
    packer = CANPacker("tesla_model3_party")
    frames = [packer.make_can_msg("DAS_bodyControls", 2, {"DAS_wiperSpeed": speed}),
              packer.make_can_msg("UI_warning", 0, {"wiperSettings": setting})]
    for i in range(1100):
      CI.update([(int(i * 1e7), frames)])
      if i == 500:
        assert not CI.CS.wipers_active, "one short wipe is not rain"
    assert CI.CS.wipers_active == rain
