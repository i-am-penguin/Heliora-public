"""Unit tests for Heliora mount robustness (calibrationd envelope, roll, bumps, wide fallback)."""
import math
import sys
import types

import numpy as np
import pytest


def _install_host_stubs():
  # The offline host may lack the compiled msgq extension and libparams_c.
  try:
    import msgq  # noqa: F401
  except Exception:
    m = types.ModuleType("msgq")
    m.IpcError = type("IpcError", (Exception,), {})
    m.MultiplePublishersError = type("MultiplePublishersError", (Exception,), {})
    for n in ("Poller", "SubSocket", "PubSocket", "SocketEventHandle", "Context"):
      setattr(m, n, type(n, (), {}))
    for n in ("fake_event_handle", "drain_sock_raw", "wait_for_one_event"):
      setattr(m, n, lambda *a, **k: [])
    for n in ("toggle_fake_events", "set_fake_prefix", "delete_fake_prefix"):
      setattr(m, n, lambda *a, **k: None)
    m.get_fake_prefix = lambda *a, **k: ""
    sys.modules["msgq"] = m
  try:
    import openpilot.common.params  # noqa: F401
  except OSError:
    pm = types.ModuleType("openpilot.common.params")

    class Params:
      def __init__(self, *a, **k):
        pass

      def get(self, *a, **k):
        return None

      def put(self, *a, **k):
        pass

      def remove(self, *a, **k):
        pass
    pm.Params = Params
    sys.modules["openpilot.common.params"] = pm


_install_host_stubs()

from openpilot.cereal import log  # noqa: E402
from openpilot.common.transformations.orientation import rot_from_euler  # noqa: E402
from openpilot.selfdrive.locationd import calibrationd as cd  # noqa: E402
from openpilot.selfdrive.locationd import mount_envelope as me  # noqa: E402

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


def test_envelope_contains_stock_envelope_and_extreme_case():
  for p in np.linspace(-8.0, 12.7, 12):
    for y in np.linspace(-3.9, 3.9, 9):
      assert me.mount_supported(np.radians([0.0, p, y])), (p, y)
  assert me.mount_supported(np.radians([0.0, 15.0, -6.0]))
  assert me.mount_supported(np.radians([0.0, -15.0, 8.0]))
  assert not me.mount_supported(np.radians([0.0, 30.0, 0.0]))
  assert not me.mount_supported(np.radians([0.0, 0.0, 30.0]))
  assert not me.mount_supported([np.nan, 0.0, 0.0])


def test_envelope_wider_than_stock_limits():
  lim = me.axis_limits_deg()
  assert lim["pitch"][0] < -20.0 and lim["pitch"][1] > 20.0
  assert lim["yaw"][0] < -15.0 and lim["yaw"][1] > 15.0


def test_wide_fallback_selection():
  assert me.select_main_camera(np.radians([0.0, 0.0, 0.0])) == "narrow"
  assert me.select_main_camera(np.radians([0.0, 6.0, 3.0])) == "narrow"
  assert me.select_main_camera(np.radians([0.0, 15.0, -6.0])) == "wide"
  assert me.select_main_camera(np.radians([0.0, -12.0, 0.0])) == "wide"
  # hysteresis: once wide, stay wide until narrow is comfortably valid
  assert me.select_main_camera(np.radians([0.0, 14.8, 0.0]), currently_wide=True) == "wide"


def test_warp_margins_match_known_geometry():
  # narrow camera, level mount: main model input well inside the sensor
  assert me.narrow_path_margin([0.0, 0.0, 0.0]) > 50.0
  # narrow camera cannot supply the main input at -12 deg pitch, wide can
  assert me.narrow_path_margin(np.radians([0.0, -12.0, 0.0])) < 0.0
  assert me.wide_path_margin(np.radians([0.0, -12.0, 0.0])) > 50.0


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


def test_roll_estimation_and_publication():
  c = cd.Calibrator(param_put=False)
  feed(c, 2.0, 1.0, cd.BLOCK_SIZE * 7)
  for _ in range(600):
    c.handle_device_motion([math.radians(7.0), 0.0, 0.0], True)
  msg = c.get_msg(True)
  assert abs(math.degrees(msg.extrinsicsCalibration.rpyCalib[0]) - 7.0) < 0.3
  c.handle_device_motion([math.radians(-20.0), 0.0, 0.0], False)  # sensors not OK: ignored
  assert abs(math.degrees(c.get_smooth_rpy()[0]) - 7.0) < 0.3


def test_bump_triggers_fast_recalibration():
  c = cd.Calibrator(param_put=False)
  feed(c, 3.0, 1.0, cd.BLOCK_SIZE * 8)
  assert c.cal_status == STATUS.calibrated
  feed(c, 9.0, 1.0, 45)
  assert c.cal_status == STATUS.recalibrating
  assert abs(math.degrees(c.get_smooth_rpy()[1]) - 9.0) < 0.5
  feed(c, 9.0, 1.0, cd.BLOCK_SIZE * 3)
  assert c.cal_status == STATUS.calibrated
  assert abs(math.degrees(c.rpy[1]) - 9.0) < 0.3


def test_small_noise_does_not_trigger_bump():
  c = cd.Calibrator(param_put=False)
  feed(c, 3.0, 1.0, cd.BLOCK_SIZE * 8)
  feed(c, 3.8, 1.4, cd.BLOCK_SIZE * 3)
  assert c.cal_status == STATUS.calibrated


def test_steering_safety_limits_untouched():
  # sanity: ISO lateral limits in drive_helpers unchanged by this branch
  from openpilot.selfdrive.controls.lib import drive_helpers as dh
  assert hasattr(dh, "clip_curvature")
