import unittest

import numpy as np

from openpilot.common.transformations.camera import DEVICE_CAMERAS, view_frame_from_device_frame
from openpilot.common.transformations.model import get_warp_matrix, medmodel_intrinsics, sbigmodel_intrinsics
from openpilot.common.transformations.orientation import rot_from_euler
from openpilot.selfdrive.modeld.lateral_offset import (
  BLINDSPOT_SCALE,
  CAMERA_OFFSET_MAX,
  CAMERA_OFFSET_MIN,
  CLEAR_HOLD_S,
  MAX_BUFFER_OFFSET,
  MAX_OFFSET_ACCEL,
  MAX_OFFSET_RATE,
  MAX_TOTAL_OFFSET,
  MIN_OPPOSITE_LANE_CLEARANCE,
  MIN_SPEED_MS,
  CameraOffsetHelper,
  LaneGeometry,
  LateralBufferController,
  apply_camera_offset,
  clamp_camera_offset,
)

ALONGSIDE_OFFSET = MAX_BUFFER_OFFSET * BLINDSPOT_SCALE

# Typical comma four / openpilot intrinsics
TEST_INTRINSICS = np.array([
  [2648.0, 0.0, 964.0],
  [0.0, 2648.0, 604.0],
  [0.0, 0.0, 1.0],
], dtype=np.float32)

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

DT = 0.05  # 20 Hz modeld


def approx(value, rel=1e-6, abs_tol=1e-12):
  class _Approx:
    def __eq__(self, other):
      return abs(float(other) - float(value)) <= max(abs_tol, rel * abs(float(value)))
  return _Approx()


class TestCameraOffset(unittest.TestCase):
  def test_clamp_camera_offset(self):
    assert clamp_camera_offset(0.0) == 0.0
    assert clamp_camera_offset(0.05) == approx(0.05)
    assert clamp_camera_offset(-0.15) == approx(-0.15)
    assert clamp_camera_offset(0.8) == approx(CAMERA_OFFSET_MAX)
    assert clamp_camera_offset(-0.8) == approx(CAMERA_OFFSET_MIN)
    assert clamp_camera_offset(None) == 0.0
    assert clamp_camera_offset(float("nan")) == 0.0
    assert clamp_camera_offset(float("inf")) == 0.0

  def test_zero_offset_is_exact_identity(self):
    base = np.array([[1.2, 0.01, 10.0], [-0.02, 1.1, 20.0], [0.0, 0.0, 1.0]], dtype=np.float32)
    out = apply_camera_offset(base, TEST_INTRINSICS, 1.22, 0.0)
    np.testing.assert_array_equal(out, base)

  def test_shear_matrix_matches_sunnypilot_pr1614(self):
    # From sunnypilot PR #1614: offset=0.04, height=1.22, cy=604 ->
    # shear[0,1] = 0.04 / 1.22 = 0.032787, shear[0,2] = -0.04 / 1.22 * 604 = -19.8033
    eye = np.eye(3, dtype=np.float32)
    out = apply_camera_offset(eye, TEST_INTRINSICS, 1.22, 0.04)
    assert out[0, 0] == approx(1.0)
    assert out[0, 1] == approx(0.04 / 1.22, rel=1e-5)
    assert out[0, 2] == approx(-(0.04 / 1.22) * 604.0, rel=1e-5)
    np.testing.assert_array_equal(out[1], [0.0, 1.0, 0.0])
    np.testing.assert_array_equal(out[2], [0.0, 0.0, 1.0])

  def test_height_floor_guards_against_zero_height(self):
    eye = np.eye(3, dtype=np.float32)
    out = apply_camera_offset(eye, TEST_INTRINSICS, 0.0, 0.1)
    assert np.all(np.isfinite(out))
    assert out[0, 1] == approx(0.1 / 0.5, rel=1e-5)

  def test_helper_smoothing_and_apply(self):
    helper = CameraOffsetHelper()
    helper.set_offset(0.10)
    for _ in range(150):
      helper.step()
    assert helper.actual_offset == approx(0.10, abs_tol=1e-4)

    base = np.eye(3, dtype=np.float32)
    m_main, m_extra = helper.apply(base, base, 1.22, extra_offset=-0.04)
    np.testing.assert_allclose(m_main, apply_camera_offset(base, medmodel_intrinsics, 1.22, 0.06), atol=1e-5)
    np.testing.assert_allclose(m_extra, apply_camera_offset(base, sbigmodel_intrinsics, 1.22, 0.06), atol=1e-5)

  def test_offset_is_a_pure_sideways_shift_on_a_tilted_mount(self):
    """A camera offset_m to the right sees every point on the road offset_m further left, at any distance."""
    camera = DEVICE_CAMERAS[("mici", "os04c10")]
    height, offset = 1.3, 0.4
    points = [(10.0, 0.0), (10.0, -1.8), (30.0, 1.8), (120.0, 0.0)]  # meters forward, right
    helper = CameraOffsetHelper()
    for pitch, yaw, roll in [(0, 0, 0), (-1.4, 1.4, 0), (1.4, 0, 0), (15, -6, 0), (-15, 8, 5)]:
      rpy = np.radians([roll, pitch, yaw])
      cameras = [(camera.narrow_road.intrinsics, medmodel_intrinsics), (camera.wide_road.intrinsics, sbigmodel_intrinsics)]
      bases = [get_warp_matrix(rpy, cam_k, i == 1) for i, (cam_k, _) in enumerate(cameras)]
      warps = helper.apply(bases[0], bases[1], height, extra_offset=offset)
      for warp, (cam_k, model_k) in zip(warps, cameras, strict=True):
        for x, y in points:
          pixel = cam_k @ view_frame_from_device_frame @ rot_from_euler(rpy) @ [x, y, height]
          seen = np.linalg.solve(warp.astype(float), pixel)
          expected = model_k @ view_frame_from_device_frame @ [x, y - offset, height]
          np.testing.assert_allclose(seen[:2] / seen[2], expected[:2] / expected[2], atol=0.05)

  def test_yaw_turns_the_camera_to_the_right(self):
    camera, yaw = DEVICE_CAMERAS[("mici", "os04c10")], 0.01
    rpy = np.radians([0.0, -1.4, 1.4])
    cameras = [(camera.narrow_road.intrinsics, medmodel_intrinsics), (camera.wide_road.intrinsics, sbigmodel_intrinsics)]
    bases = [get_warp_matrix(rpy, cam_k, i == 1) for i, (cam_k, _) in enumerate(cameras)]
    warps = CameraOffsetHelper().apply(bases[0], bases[1], 1.3, extra_yaw=yaw)
    for warp, (cam_k, model_k) in zip(warps, cameras, strict=True):
      pixel = cam_k @ view_frame_from_device_frame @ rot_from_euler(rpy) @ [30.0, 0.0, 1.3]
      seen = np.linalg.solve(warp.astype(float), pixel)
      expected = model_k @ view_frame_from_device_frame @ [30.0, -30.0 * yaw, 1.3]
      np.testing.assert_allclose(seen[:2] / seen[2], expected[:2] / expected[2], atol=0.05)


class TestLateralBufferController(unittest.TestCase):
  def test_default_disabled_returns_zero(self):
    ctrl = LateralBufferController()
    for _ in range(100):
      off = ctrl.update(
        enabled=False, lat_active=True, v_ego=25.0,
        left_blindspot=True, right_blindspot=False,
        lane_change_active=False, lanes=STANDARD_LANES, dt=DT,
      )
      assert off == 0.0

  def test_left_blindspot_shifts_right_and_ramps_smoothly(self):
    ctrl = LateralBufferController()
    prev = 0.0
    for _ in range(120):  # 6.0 seconds
      off = ctrl.update(
        enabled=True, lat_active=True, v_ego=25.0,
        left_blindspot=True, right_blindspot=False,
        lane_change_active=False, lanes=STANDARD_LANES, dt=DT,
      )
      assert abs(off - prev) <= MAX_OFFSET_RATE * DT + 1e-9
      prev = off
    # Negative offset = shift car RIGHT away from left vehicle
    assert ctrl.current_offset == approx(-ALONGSIDE_OFFSET, abs_tol=1e-6)

    # Smoothly return to center when clear
    for _ in range(120):
      off = ctrl.update(
        enabled=True, lat_active=True, v_ego=25.0,
        left_blindspot=False, right_blindspot=False,
        lane_change_active=False, lanes=STANDARD_LANES, dt=DT,
      )
      assert abs(off - prev) <= MAX_OFFSET_RATE * DT + 1e-9
      prev = off
    assert ctrl.current_offset == 0.0

  def test_right_blindspot_shifts_left(self):
    ctrl = LateralBufferController()
    for _ in range(120):
      ctrl.update(
        enabled=True, lat_active=True, v_ego=25.0,
        left_blindspot=False, right_blindspot=True,
        lane_change_active=False, lanes=STANDARD_LANES, dt=DT,
      )
    # Positive offset = shift car LEFT away from right vehicle
    assert ctrl.current_offset == approx(ALONGSIDE_OFFSET, abs_tol=1e-6)

  def test_disabled_below_min_speed(self):
    ctrl = LateralBufferController()
    for _ in range(60):
      off = ctrl.update(
        enabled=True, lat_active=True, v_ego=MIN_SPEED_MS - 0.1,
        left_blindspot=True, right_blindspot=False,
        lane_change_active=False, lanes=STANDARD_LANES, dt=DT,
      )
      assert off == 0.0

    # At exactly 40 km/h it activates
    off = ctrl.update(
      enabled=True, lat_active=True, v_ego=MIN_SPEED_MS,
      left_blindspot=True, right_blindspot=False,
      lane_change_active=False, lanes=STANDARD_LANES, dt=DT,
    )
    assert off < 0.0

  def test_disabled_during_lane_change(self):
    ctrl = LateralBufferController()
    for _ in range(60):
      ctrl.update(
        enabled=True, lat_active=True, v_ego=25.0,
        left_blindspot=True, right_blindspot=False,
        lane_change_active=False, lanes=STANDARD_LANES, dt=DT,
      )
    assert ctrl.current_offset == approx(-ALONGSIDE_OFFSET)

    # Trigger lane change -> smoothly returns to 0
    prev = ctrl.current_offset
    for _ in range(120):
      off = ctrl.update(
        enabled=True, lat_active=True, v_ego=25.0,
        left_blindspot=True, right_blindspot=False,
        lane_change_active=True, lanes=STANDARD_LANES, dt=DT,
      )
      assert abs(off - prev) <= MAX_OFFSET_RATE * DT + 1e-9
      prev = off
    assert ctrl.current_offset == 0.0

  def test_disabled_when_both_sides_occupied(self):
    ctrl = LateralBufferController()
    for _ in range(60):
      ctrl.update(
        enabled=True, lat_active=True, v_ego=25.0,
        left_blindspot=True, right_blindspot=False,
        lane_change_active=False, lanes=STANDARD_LANES, dt=DT,
      )
    assert ctrl.current_offset == approx(-ALONGSIDE_OFFSET)

    # Second vehicle arrives on right -> ramps back to center
    for _ in range(120):
      ctrl.update(
        enabled=True, lat_active=True, v_ego=25.0,
        left_blindspot=True, right_blindspot=True,
        lane_change_active=False, lanes=STANDARD_LANES, dt=DT,
      )
    assert ctrl.current_offset == 0.0

  def test_clamped_in_narrow_lane_and_disabled_when_opposite_line_close(self):
    ctrl = LateralBufferController()
    # 3.0 m wide lane -> half-width 1.50 m -> room = 1.50 - 1.35 = 0.15 m
    narrow = LaneGeometry(left_lane_y=-1.50, left_lane_prob=0.9, right_lane_y=1.50, right_lane_prob=0.9)
    for _ in range(120):
      ctrl.update(
        enabled=True, lat_active=True, v_ego=25.0,
        left_blindspot=True, right_blindspot=False,
        lane_change_active=False, lanes=narrow, dt=DT,
      )
    expected = -(1.50 - MIN_OPPOSITE_LANE_CLEARANCE)
    assert ctrl.current_offset == approx(expected, abs_tol=1e-6)

    # Opposite lane line too close (1.30 m < 1.35 m) -> ramps to 0
    too_close = LaneGeometry(left_lane_y=-1.80, left_lane_prob=0.9, right_lane_y=1.30, right_lane_prob=0.9)
    for _ in range(120):
      ctrl.update(
        enabled=True, lat_active=True, v_ego=25.0,
        left_blindspot=True, right_blindspot=False,
        lane_change_active=False, lanes=too_close, dt=DT,
      )
    assert ctrl.current_offset == 0.0

  def test_buffer_still_works_when_opposite_lane_not_confident(self):
    # Painted lines faded: buffer must keep working from the model-path corridor.
    ctrl = LateralBufferController()
    low_prob = LaneGeometry(left_lane_y=-1.80, left_lane_prob=0.9, right_lane_y=1.80, right_lane_prob=0.3)
    for _ in range(120):
      off = ctrl.update(
        enabled=True, lat_active=True, v_ego=25.0,
        left_blindspot=True, right_blindspot=False,
        lane_change_active=False, lanes=low_prob, dt=DT,
      )
    assert off < 0.0
    assert abs(off) <= MAX_BUFFER_OFFSET + 1e-9

  def test_buffer_works_with_no_lane_lines_using_road_edges(self):
    ctrl = LateralBufferController()
    no_lines = LaneGeometry(
      left_lane_y=None, left_lane_prob=0.05,
      right_lane_y=None, right_lane_prob=0.05,
      left_road_edge_y=-3.60, left_road_edge_std=0.2,
      right_road_edge_y=3.60, right_road_edge_std=0.2,
    )
    for _ in range(120):
      off = ctrl.update(
        enabled=True, lat_active=True, v_ego=25.0,
        left_blindspot=True, right_blindspot=False,
        lane_change_active=False, lanes=no_lines, dt=DT,
      )
    assert off < 0.0

  def test_bounded_by_confident_opposite_road_edge(self):
    ctrl = LateralBufferController()
    # Lane line is wide enough (1.80 m), but a barrier/road edge is at 1.55 m
    # Room from road edge = 1.55 - 1.45 = 0.10 m
    tight_edge = LaneGeometry(
      left_lane_y=-1.80, left_lane_prob=0.9,
      right_lane_y=1.80, right_lane_prob=0.9,
      right_road_edge_y=1.55, right_road_edge_std=0.3,
    )
    for _ in range(120):
      ctrl.update(
        enabled=True, lat_active=True, v_ego=25.0,
        left_blindspot=True, right_blindspot=False,
        lane_change_active=False, lanes=tight_edge, dt=DT,
      )
    assert ctrl.current_offset == approx(-0.10, abs_tol=1e-6)

  def test_shift_starts_and_stops_gently(self):
    ctrl = LateralBufferController()
    prev = prev_rate = 0.0
    for i in range(300):
      off = ctrl.update(enabled=True, lat_active=True, v_ego=25.0, left_blindspot=i < 150, right_blindspot=False,
                        lane_change_active=False, lanes=STANDARD_LANES, dt=DT, left_threat_scale=1.0 if i < 150 else 0.0)
      rate = (off - prev) / DT
      assert abs(rate) <= MAX_OFFSET_RATE + 1e-9
      assert abs(rate - prev_rate) <= MAX_OFFSET_ACCEL * DT + 1e-9
      assert -MAX_BUFFER_OFFSET - 1e-9 <= off <= 1e-9
      prev, prev_rate = off, rate
      if i == 149:
        assert off == approx(-(1.80 - MIN_OPPOSITE_LANE_CLEARANCE), abs_tol=1e-6)
    assert ctrl.current_offset == 0.0

  def test_flickering_blind_spot_does_not_wobble(self):
    ctrl = LateralBufferController()
    offsets = [ctrl.update(enabled=True, lat_active=True, v_ego=25.0, left_blindspot=(i // 10) % 2 == 0, right_blindspot=False,
                           lane_change_active=False, lanes=STANDARD_LANES, dt=DT) for i in range(200)]
    assert np.all(np.diff(offsets) <= 1e-9)
    assert offsets[-1] == approx(-ALONGSIDE_OFFSET, abs_tol=1e-6)

  def test_warning_that_stops_because_of_the_shift_does_not_wobble(self):
    ctrl = LateralBufferController()
    offsets = [0.0]
    for _ in range(600):
      threat = 1.0 if offsets[-1] > -0.40 else BLINDSPOT_SCALE
      offsets.append(ctrl.update(enabled=True, lat_active=True, v_ego=25.0, left_blindspot=True, right_blindspot=False,
                                 lane_change_active=False, lanes=STANDARD_LANES, dt=DT, left_threat_scale=threat))
    assert np.all(np.diff(offsets) <= 1e-9)
    assert offsets[-1] < -0.40

  def test_new_vehicle_on_the_other_side_ends_the_hold(self):
    ctrl = LateralBufferController()
    for i in range(200):
      off = ctrl.update(enabled=True, lat_active=True, v_ego=25.0, left_blindspot=i < 100, right_blindspot=i >= 100,
                        lane_change_active=False, lanes=STANDARD_LANES, dt=DT)
      if i == 100:
        assert ctrl.target_offset == approx(ALONGSIDE_OFFSET)
    assert off == approx(ALONGSIDE_OFFSET, abs_tol=1e-6)
    assert CLEAR_HOLD_S > 0.5  # longer than the gap between two Tesla blind-spot messages

  def test_narrow_lane_limit_holds_while_the_car_catches_up(self):
    """The shifted image shows the opposite line too far away until the car has moved. The limit must not follow it."""
    half_width = 1.6
    for right_prob in (0.9, 0.3):
      ctrl, moved, furthest = LateralBufferController(), 0.0, 0.0
      for _ in range(400):
        seen = moved - ctrl.current_offset  # + = the car looks left of the center it was given
        lanes = LaneGeometry(left_lane_y=-half_width + seen, left_lane_prob=right_prob, right_lane_y=half_width + seen, right_lane_prob=0.9)
        off = ctrl.update(enabled=True, lat_active=True, v_ego=25.0, left_blindspot=True, right_blindspot=False,
                          lane_change_active=False, lanes=lanes, dt=DT, left_threat_scale=1.0)
        moved += (off - moved) * DT / 2.0  # the car follows with a 2 s lag
        furthest = min(furthest, off)
      assert -(half_width - MIN_OPPOSITE_LANE_CLEARANCE) - 1e-6 <= furthest < -0.05

  def test_camera_offset_and_buffer_stay_inside_the_checked_shift(self):
    helper = CameraOffsetHelper()
    helper.actual_offset = CAMERA_OFFSET_MAX
    base = np.eye(3, dtype=np.float32)
    warp, _ = helper.apply(base, base, 1.22, extra_offset=MAX_BUFFER_OFFSET)
    np.testing.assert_allclose(warp, apply_camera_offset(base, medmodel_intrinsics, 1.22, MAX_TOTAL_OFFSET))

  def test_resets_immediately_when_lat_inactive(self):
    ctrl = LateralBufferController()
    for _ in range(60):
      ctrl.update(
        enabled=True, lat_active=True, v_ego=25.0,
        left_blindspot=True, right_blindspot=False,
        lane_change_active=False, lanes=STANDARD_LANES, dt=DT,
      )
    assert ctrl.current_offset < 0.0
    off = ctrl.update(
      enabled=True, lat_active=False, v_ego=25.0,
      left_blindspot=True, right_blindspot=False,
      lane_change_active=False, lanes=STANDARD_LANES, dt=DT,
    )
    assert off == 0.0
    assert ctrl.current_offset == 0.0
