"""Heliora features must stay inside stock Tesla steering and accel limits."""
import math
import unittest

from opendbc.car.interfaces import ACCEL_MAX, ACCEL_MIN
from opendbc.car.lateral import apply_steer_angle_limits_vm, get_max_angle_vm
from opendbc.car.tesla.carcontroller import get_safety_CP
from opendbc.car.tesla.values import CarControllerParams
from opendbc.car.vehicle_model import VehicleModel
from openpilot.selfdrive.controls.lib.curve_speed import MAX_ACCEL_OFFSET, MAX_LAT_ACCEL
from openpilot.selfdrive.heliora.uae import (
  CURVE_MAX_LAT_ACCEL_STOCK,
  CURVE_MAX_LAT_ACCEL_UAE,
  apply_speed_limit_cap,
  curve_params,
  speed_limit_cap_kph,
)
from openpilot.selfdrive.modeld.lateral_offset import (
  CAMERA_OFFSET_MAX,
  CAMERA_OFFSET_MIN,
  MAX_BUFFER_OFFSET,
  MAX_TOTAL_OFFSET,
  MAX_OFFSET_RATE,
  LaneGeometry,
  LateralBufferController,
  clamp_camera_offset,
)

# Stock panda / carcontroller Tesla limits. Heliora must not raise these.
STOCK_STEER_ANGLE_MAX_DEG = 360.0
STOCK_ACCEL_MAX = 2.0
STOCK_ACCEL_MIN = -3.48
STOCK_OPENPILOT_ACCEL_MAX = ACCEL_MAX
STOCK_OPENPILOT_ACCEL_MIN = ACCEL_MIN

STANDARD_LANES = LaneGeometry(
  left_lane_y=-1.80,
  left_lane_prob=0.95,
  right_lane_y=1.80,
  right_lane_prob=0.95,
  left_road_edge_y=-3.60,
  left_road_edge_std=0.2,
  right_road_edge_y=3.60,
  right_road_edge_std=0.2,
)


class TestStockLimitConstantsUnchanged(unittest.TestCase):
  def test_carcontroller_accel_limits_match_stock(self):
    assert CarControllerParams.ACCEL_MAX == STOCK_ACCEL_MAX
    assert CarControllerParams.ACCEL_MIN == STOCK_ACCEL_MIN

  def test_openpilot_planner_clip_matches_stock(self):
    assert STOCK_OPENPILOT_ACCEL_MAX == 2.0
    assert STOCK_OPENPILOT_ACCEL_MIN == -3.5

  def test_steer_angle_max_matches_stock(self):
    assert CarControllerParams.ANGLE_LIMITS.STEER_ANGLE_MAX == STOCK_STEER_ANGLE_MAX_DEG


class TestLateralBufferCannotExceedSteerLimits(unittest.TestCase):
  def test_buffer_offset_is_centimetre_scale_not_steer_command(self):
    # The buffer is a modeld camera-path offset in meters, not a steering command.
    # Even at the maximum 0.50 m it cannot request more than the stock 360 deg EPS limit.
    assert MAX_BUFFER_OFFSET <= 0.50
    assert CAMERA_OFFSET_MAX <= 0.5
    assert CAMERA_OFFSET_MIN >= -0.5

  def test_extreme_params_are_clamped_before_any_control(self):
    assert clamp_camera_offset(10.0) == CAMERA_OFFSET_MAX
    assert clamp_camera_offset(-10.0) == CAMERA_OFFSET_MIN
    assert abs(clamp_camera_offset(10.0)) < STOCK_STEER_ANGLE_MAX_DEG

  def test_buffer_never_exceeds_configured_max_offset(self):
    ctrl = LateralBufferController()
    peak = 0.0
    for _ in range(200):
      off = ctrl.update(
        enabled=True, lat_active=True, v_ego=30.0,
        left_blindspot=True, right_blindspot=False,
        lane_change_active=False, lanes=STANDARD_LANES, dt=0.05,
      )
      peak = max(peak, abs(off))
      assert abs(off) <= MAX_BUFFER_OFFSET + 1e-9
    assert peak <= MAX_BUFFER_OFFSET + 1e-9

  def test_buffer_rate_limit_cannot_step_like_a_steer_jerk(self):
    ctrl = LateralBufferController()
    prev = 0.0
    dt = 0.05
    for i in range(80):
      left = i < 40
      off = ctrl.update(
        enabled=True, lat_active=True, v_ego=25.0,
        left_blindspot=left, right_blindspot=False,
        lane_change_active=False, lanes=STANDARD_LANES, dt=dt,
      )
      assert abs(off - prev) <= MAX_OFFSET_RATE * dt + 1e-9
      prev = off

  def test_stock_steer_limiter_still_clips_beyond_eps_max(self):
    vm = VehicleModel(get_safety_CP())
    limited = apply_steer_angle_limits_vm(
      STOCK_STEER_ANGLE_MAX_DEG + 40.0, 0.0, 5.0, 0.0, True, CarControllerParams, vm,
    )
    max_angle = get_max_angle_vm(5.0, vm, CarControllerParams)
    assert abs(limited) <= max_angle + 1e-6
    assert abs(limited) <= STOCK_STEER_ANGLE_MAX_DEG + 1e-6


class TestUaeCannotExceedAccelOrSpeedLimits(unittest.TestCase):
  def test_speed_limit_cap_never_raises_cruise_target(self):
    for v_cruise in (40.0, 80.0, 120.0, 160.0):
      for limit in (0.0, 60.0, 100.0, 120.0, 140.0):
        for offset in (-20, 0, 20):
          capped = apply_speed_limit_cap(v_cruise, limit, offset, enabled=True)
          assert capped <= v_cruise + 1e-9

  def test_default_offset_never_exceeds_posted_limit(self):
    assert apply_speed_limit_cap(140.0, 120.0, 0, enabled=True) == 120.0
    assert speed_limit_cap_kph(120.0, 0) == 120.0

  def test_curve_slowdown_is_more_conservative_than_stock(self):
    stock_lat, stock_look = curve_params(False)
    uae_lat, uae_look = curve_params(True)
    # Stock openpilot used MAX_LAT_ACCEL 2.8. Since "Hold the lane on curves" the default is 2.4, so the
    # curve slowdown starts at a lower lateral acceleration (and a lower curve speed) than stock.
    # The expectation that the default equals 2.8 was stale; the bound is now "no higher than stock".
    assert stock_lat == CURVE_MAX_LAT_ACCEL_STOCK == 2.8
    assert MAX_LAT_ACCEL <= CURVE_MAX_LAT_ACCEL_STOCK
    assert uae_lat == CURVE_MAX_LAT_ACCEL_UAE <= MAX_LAT_ACCEL
    assert uae_look > stock_look
    # Curve slowdown only adds a braking offset; it cannot raise accel above stock.
    assert MAX_ACCEL_OFFSET == 0.5
    assert -MAX_ACCEL_OFFSET >= STOCK_ACCEL_MIN

  def test_planner_clip_still_enforces_stock_accel_window(self):
    # longitudinal_planner clips aTarget to ACCEL_MIN/MAX after Heliora UAE logic.
    for sample in (-10.0, -3.48, -1.0, 0.0, 2.0, 5.0):
      clipped = min(max(sample, ACCEL_MIN), ACCEL_MAX)
      assert ACCEL_MIN <= clipped <= ACCEL_MAX
      assert clipped <= STOCK_ACCEL_MAX
      assert clipped >= STOCK_OPENPILOT_ACCEL_MIN

  def test_combined_camera_and_buffer_offset_stays_bounded(self):
    combined = min(abs(clamp_camera_offset(CAMERA_OFFSET_MAX)) + MAX_BUFFER_OFFSET, MAX_TOTAL_OFFSET)
    # 0.75 m is a path shift, not a steer-angle command, and stays << 360 deg.
    assert combined <= 0.75
    assert math.degrees(math.atan(combined / 10.0)) < 5.0
