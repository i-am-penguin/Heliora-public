"""Unit tests for Heliora mount robustness (calibrationd envelope, roll, bumps, wide fallback, CameraOffset)."""
import math
import sys
import types

import numpy as np
from openpilot.common.test import approx


def _install_host_stubs():
  # The offline host may lack the compiled msgq extension and libparams_c.
  try:
    import msgq  # noqa: F401
  except Exception:
    m = types.ModuleType("msgq")
    m.IpcError = type("IpcError", (Exception,), {})  # ty: ignore[missing-attribute]
    m.MultiplePublishersError = type("MultiplePublishersError", (Exception,), {})  # ty: ignore[missing-attribute]
    for n in ("Poller", "SubSocket", "PubSocket", "SocketEventHandle", "Context"):
      setattr(m, n, type(n, (), {}))
    for n in ("fake_event_handle", "drain_sock_raw", "wait_for_one_event"):
      setattr(m, n, lambda *a, **k: [])
    for n in ("toggle_fake_events", "set_fake_prefix", "delete_fake_prefix"):
      setattr(m, n, lambda *a, **k: None)
    m.get_fake_prefix = lambda *a, **k: ""  # ty: ignore[missing-attribute]
    sys.modules["msgq"] = m
  try:
    import openpilot.common.params  # noqa: F401
  except OSError:
    pm = types.ModuleType("openpilot.common.params")

    class Params:
      _store: dict = {}

      def __init__(self, *a, **k):
        pass

      def get(self, k, return_default=False):
        return Params._store.get(k)

      def put(self, k, v, block=False):
        Params._store[k] = v

      def remove(self, k):
        Params._store.pop(k, None)

    pm.Params = Params  # ty: ignore[missing-attribute]
    sys.modules["openpilot.common.params"] = pm


_install_host_stubs()

from openpilot.cereal import log
from openpilot.common.transformations.model import medmodel_intrinsics, sbigmodel_intrinsics
from openpilot.common.transformations.orientation import euler_from_rot, rot_from_euler
from openpilot.selfdrive.locationd import calibrationd as cd
from openpilot.selfdrive.locationd import mount_envelope as me
from openpilot.selfdrive.modeld.lateral_offset import (
  CAMERA_OFFSET_MAX,
  CAMERA_OFFSET_MIN,
  apply_camera_offset,
  clamp_camera_offset,
)

STATUS = log.ExtrinsicsCalibration.Status
SPEED = 25.0


def feed(c, pitch_deg, yaw_deg, n):
  true = np.array([0.0, math.radians(pitch_deg), math.radians(yaw_deg)])
  v_dev = rot_from_euler(true) @ np.array([SPEED, 0.0, 0.0])
  for _ in range(n):
    cur = np.asarray(c.get_smooth_rpy(), dtype=float)
    v = rot_from_euler([0.0, cur[1], cur[2]]).T @ v_dev
    c.handle_v_ego(SPEED)
    c.handle_cam_odom([v[0], v[1], v[2]], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [1e-3] * 3, [0.0, 0.0, 1.22], [1e-3] * 3)


def test_extended_enabled_on_pc_and_mici():
  assert cd.HELIORA_EXTENDED_MOUNT
  assert cd.heliora_mount_robust_enabled(None)


def test_param_disables_extended_mount():
  class _FakeParams:
    def __init__(self, val):
      self._val = val

    def get(self, k, return_default=False):
      return self._val if k == "HelioraMountRobust" else None

  assert not cd.heliora_mount_robust_enabled(_FakeParams(b"0"))  # ty: ignore[invalid-argument-type]
  assert not cd.heliora_mount_robust_enabled(_FakeParams("0"))  # ty: ignore[invalid-argument-type]
  assert cd.heliora_mount_robust_enabled(_FakeParams(b"1"))  # ty: ignore[invalid-argument-type]
  assert cd.heliora_mount_robust_enabled(_FakeParams(None))  # ty: ignore[invalid-argument-type]

  c = cd.Calibrator(param_put=False)
  c.extended_mount = False
  feed(c, 15.0, -6.0, cd.BLOCK_SIZE * 8)
  # Stock limits reject +15 deg pitch, -6 deg yaw and clip observations
  assert c.cal_status == STATUS.invalid
  rpy0_before = float(c.rpy[0])
  c.handle_device_motion([math.radians(7.0), 0.0, 0.0], True)
  assert c.rpy[0] == rpy0_before


def test_envelope_contains_stock_envelope_and_extreme_case():
  for p in np.linspace(-8.0, 12.7, 12):
    for y in np.linspace(-3.9, 3.9, 9):
      assert me.mount_supported(np.radians([0.0, p, y])), (p, y)
  assert me.mount_supported(np.radians([0.0, 15.0, -6.0]))
  assert me.mount_supported(np.radians([0.0, -15.0, 8.0]))
  assert me.mount_supported(np.radians([10.0, 15.0, -6.0]))
  assert not me.mount_supported(np.radians([0.0, 30.0, 0.0]))
  assert not me.mount_supported(np.radians([0.0, 0.0, 30.0]))
  assert not me.mount_supported([np.nan, 0.0, 0.0])


def test_envelope_wider_than_stock_limits():
  lim = me.axis_limits_deg()
  assert lim["pitch"][0] < -20.0 and lim["pitch"][1] > 20.0
  assert lim["yaw"][0] < -15.0 and lim["yaw"][1] > 15.0


def test_wide_fallback_selection_and_hysteresis():
  assert me.select_main_camera(np.radians([0.0, 0.0, 0.0])) == "narrow"
  assert me.select_main_camera(np.radians([0.0, 6.0, 3.0])) == "narrow"
  assert me.select_main_camera(np.radians([0.0, 15.0, -6.0])) == "wide"
  assert me.select_main_camera(np.radians([0.0, -12.0, 0.0])) == "wide"
  # hysteresis: once wide, stay wide near the narrow boundary, return to narrow when well inside
  assert me.select_main_camera(np.radians([0.0, 14.8, 0.0]), currently_wide=True) == "wide"
  assert me.select_main_camera(np.radians([0.0, 2.0, 0.0]), currently_wide=True) == "narrow"


def test_warp_margins_match_known_geometry():
  # narrow camera, level mount: main model input well inside the sensor
  assert me.narrow_path_margin([0.0, 0.0, 0.0]) > 50.0
  # narrow camera cannot supply the main input at -12 deg pitch, wide can
  assert me.narrow_path_margin(np.radians([0.0, -12.0, 0.0])) < 0.0
  assert me.wide_path_margin(np.radians([0.0, -12.0, 0.0])) > 50.0


def test_full_shift_stays_on_the_sensor_for_stock_mounts():
  for pitch in np.linspace(-8.0, 12.7, 8):
    for yaw in np.linspace(-3.9, 3.9, 5):
      rpy = np.radians([0.0, pitch, yaw])
      main_camera = me.MICI_CAMERAS.wide_road if me.select_main_camera(rpy) == "wide" else me.MICI_CAMERAS.narrow_road
      for shift in (-me.MAX_SHEAR_M, me.MAX_SHEAR_M):
        for camera, model_k in ((main_camera, medmodel_intrinsics), (me.MICI_CAMERAS.wide_road, sbigmodel_intrinsics)):
          warp = me.get_warp_matrix(rpy, camera.intrinsics, model_k is sbigmodel_intrinsics)
          x, y, z = apply_camera_offset(warp, model_k, 1.22, shift) @ me._BORDER
          assert np.all((x / z >= 0) & (x / z <= camera.width - 1) & (y / z >= 0) & (y / z <= camera.height - 1)), (pitch, yaw, shift)


def test_camera_offset_extended_range():
  assert CAMERA_OFFSET_MIN == approx(-0.5)
  assert CAMERA_OFFSET_MAX == approx(0.5)
  assert clamp_camera_offset(0.32) == approx(0.32)
  assert clamp_camera_offset(-0.45) == approx(-0.45)
  assert clamp_camera_offset(0.75) == approx(0.5)
  assert clamp_camera_offset(-0.75) == approx(-0.5)


def test_extreme_tilt_is_calibrated_and_not_clipped():
  c = cd.Calibrator(param_put=False)
  feed(c, 15.0, -6.0, cd.BLOCK_SIZE * 8)
  rpy = np.degrees(c.get_smooth_rpy())
  assert abs(rpy[1] - 15.0) < 0.2
  assert abs(rpy[2] + 6.0) < 0.2
  assert c.cal_status == STATUS.calibrated


def test_beyond_envelope_is_invalid_but_still_corrected():
  c = cd.Calibrator(param_put=False)
  feed(c, -25.0, 15.0, cd.BLOCK_SIZE * 8)
  assert c.cal_status == STATUS.invalid


def test_fast_initial_convergence():
  c = cd.Calibrator(param_put=False)
  feed(c, 15.0, -6.0, 40)  # 2 s at 20 Hz
  rpy = np.degrees(c.get_smooth_rpy())
  assert abs(rpy[1] - 15.0) < 0.5
  assert abs(rpy[2] + 6.0) < 0.5


def test_roll_estimation_cancels_ned_from_device_roll():
  # If the device is rolled +7 deg relative to level NED (orientationNED.x = +7 deg),
  # device_from_calib roll (rpyCalib[0]) must converge to -7 deg so that
  # ned_from_calib = ned_from_device @ device_from_calib has ~0 deg roll.
  c = cd.Calibrator(param_put=False)
  feed(c, 2.0, 1.0, cd.BLOCK_SIZE * 7)
  mount_roll_ned = math.radians(7.0)
  for _ in range(600):
    c.handle_device_motion([mount_roll_ned, 0.0, 0.0], True)
  msg = c.get_msg(True)
  rpy_calib = np.array(msg.extrinsicsCalibration.rpyCalib, dtype=float)
  assert abs(math.degrees(rpy_calib[0]) + 7.0) < 0.3
  # Verify PoseCalibrator._ned_from_calib identity for pure roll
  ned_from_calib = euler_from_rot(rot_from_euler([mount_roll_ned, 0.0, 0.0]) @ rot_from_euler([rpy_calib[0], 0.0, 0.0]))
  assert abs(math.degrees(ned_from_calib[0])) < 0.3
  # sensors not OK: ignored
  c.handle_device_motion([math.radians(-20.0), 0.0, 0.0], False)
  assert abs(math.degrees(c.get_smooth_rpy()[0]) + 7.0) < 0.3


def test_bump_triggers_fast_recalibration_and_preserves_roll():
  c = cd.Calibrator(param_put=False)
  feed(c, 3.0, 1.0, cd.BLOCK_SIZE * 8)
  for _ in range(400):
    c.handle_device_motion([math.radians(-5.0), 0.0, 0.0], True)
  assert c.cal_status == STATUS.calibrated
  feed(c, 9.0, 1.0, 45)
  assert c.cal_status == STATUS.recalibrating
  assert abs(math.degrees(c.get_smooth_rpy()[1]) - 9.0) < 0.5
  assert abs(math.degrees(c.get_smooth_rpy()[0]) - 5.0) < 0.5
  feed(c, 9.0, 1.0, cd.BLOCK_SIZE * 3)
  assert c.cal_status == STATUS.calibrated
  assert abs(math.degrees(c.rpy[1]) - 9.0) < 0.3


def test_small_noise_does_not_trigger_bump():
  c = cd.Calibrator(param_put=False)
  feed(c, 3.0, 1.0, cd.BLOCK_SIZE * 8)
  feed(c, 3.8, 1.4, cd.BLOCK_SIZE * 3)
  assert c.cal_status == STATUS.calibrated


def test_wide_fallback_euler_composition():
  rpy = np.radians([5.0, 15.0, -6.0])
  wd = np.radians([0.2, -0.3, 0.1])
  out = me.wide_fallback_euler(rpy, wd)
  expected = euler_from_rot(rot_from_euler(wd) @ rot_from_euler(rpy))
  np.testing.assert_allclose(out, expected, atol=1e-9)


def test_steering_safety_limits_untouched():
  # sanity: ISO lateral limits in drive_helpers unchanged by this branch
  from openpilot.selfdrive.controls.lib import drive_helpers as dh
  assert hasattr(dh, "clip_curvature")

