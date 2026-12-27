"""
Heliora mount envelope: how far the comma four (mici) cameras can be tilted before the
driving model's warped inputs run off the sensor.

Warp math (openpilot/common/transformations/model.py::get_warp_matrix):
  warp = K_cam @ view_from_device @ device_from_calib(rpy) @ calib_from_model
maps every model-input pixel to a source pixel in the camera frame. modeld builds two of
these (openpilot/selfdrive/modeld/modeld.py):
  * main  input "img"     : medmodel frame (512x256, f=910, cy=47.6) from the narrow road camera
  * extra input "big_img" : sbigmodel frame (512x256, f=455, cy=151.8) from the wide road camera
If any border pixel of a model input lands outside the camera image, the warp kernel fills it
with black, and the model sees a corrupted input.

comma four cameras (openpilot/common/transformations/camera.py, _os_config, OS04C10):
  narrow road 1344x760 f=1141.5, wide road 1344x760 f=425.25.

Stock calibrationd (openpilot/selfdrive/locationd/calibrationd.py) accepts, on mici,
pitch in (-8.20, +12.74) deg and yaw in (-3.96, +3.96) deg, and clips every observation to
that box (+/-0.005 rad). Stock also never estimates roll (rpyCalib[0] == 0).

Heliora accepts a calibration when either
  (a) the narrow camera can supply the main input and the wide camera the extra input, or
  (b) the wide camera can supply BOTH inputs (wide-camera fallback in modeld),
with every sampled border pixel at least MIN_MARGIN_PX inside the sensor, for any
CameraOffset + lateral-buffer shear up to +/-MAX_SHEAR_M.
"""
from __future__ import annotations

import math
from functools import lru_cache

import numpy as np

from openpilot.common.transformations.camera import DEVICE_CAMERAS
from openpilot.common.transformations.model import (
  MEDMODEL_INPUT_SIZE,
  get_warp_matrix,
  medmodel_intrinsics,
  sbigmodel_intrinsics,
)
from openpilot.common.transformations.orientation import euler_from_rot, rot_from_euler

MICI_CAMERAS = DEVICE_CAMERAS[("mici", "os04c10")]

# Required distance (px) between any model-input border sample and the sensor edge.
MIN_MARGIN_PX = 8.0
# Worst-case horizontal ground shear: CameraOffset (+/-0.30 m) + lateral buffer (+/-0.25 m).
MAX_SHEAR_M = 0.55
MIN_CAMERA_HEIGHT = 0.5
DEFAULT_CAMERA_HEIGHT = 1.22
# Dynamic pitch from suspension (braking / acceleration) that adds to the static mount pitch.
DYNAMIC_PITCH_RESERVE_DEG = 2.0

# Stock mici limits (radians), kept for reference / non-comma-four devices.
STOCK_MICI_PITCH_LIMITS = np.array([-0.143101, 0.22235988])
STOCK_PITCH_LIMITS = np.array([-0.09074112085129739, 0.17])
STOCK_YAW_LIMITS = np.array([-0.06912048084718224, 0.06912048084718235])

# Hard sanity box for the extended estimator (well outside anything the cameras can support).
SANITY_PITCH_RAD = math.radians(45.0)
SANITY_YAW_RAD = math.radians(45.0)
SANITY_ROLL_RAD = math.radians(30.0)


def _border_samples(n: int = 65) -> np.ndarray:
  w, h = MEDMODEL_INPUT_SIZE
  pts: list[tuple[float, float]] = []
  for x in np.linspace(0, w - 1, n):
    pts += [(x, 0.0), (x, h - 1.0)]
  for y in np.linspace(0, h - 1, n):
    pts += [(0.0, y), (w - 1.0, y)]
  return np.array([[x, y, 1.0] for x, y in pts]).T


_BORDER = _border_samples()


def shear_matrix(offset_m: float, height: float, intrinsics: np.ndarray) -> np.ndarray:
  """Same ground-plane shear as lateral_offset.apply_camera_offset."""
  h = float(height) if (height is not None and math.isfinite(height)) else DEFAULT_CAMERA_HEIGHT
  h = max(h, MIN_CAMERA_HEIGHT)
  s = np.eye(3)
  s[0, 1] = offset_m / h
  s[0, 2] = -(offset_m / h) * float(intrinsics[1, 2])
  return s


def warp_margin_px(rpy, cam_intrinsics: np.ndarray, cam_size: tuple[int, int], bigmodel_frame: bool,
                   shear_m: float = 0.0, height: float = DEFAULT_CAMERA_HEIGHT,
                   model_intrinsics: np.ndarray | None = None) -> float:
  """Minimum distance (px) from the model input border to the camera edge. Negative = outside."""
  w = get_warp_matrix(np.asarray(rpy, dtype=float), cam_intrinsics, bigmodel_frame)
  if shear_m != 0.0:
    mi = model_intrinsics if model_intrinsics is not None else (sbigmodel_intrinsics if bigmodel_frame else medmodel_intrinsics)
    w = shear_matrix(shear_m, height, mi) @ w
  p = w @ _BORDER
  z = p[2]
  if np.any(z <= 1e-6):
    return -1e3
  uv = p[:2] / z
  width, hgt = cam_size
  m = np.minimum.reduce([uv[0], (width - 1) - uv[0], uv[1], (hgt - 1) - uv[1]])
  return float(np.min(m))


def _cam(cam) -> tuple[np.ndarray, tuple[int, int]]:
  return cam.intrinsics, (cam.width, cam.height)


def narrow_path_margin(rpy, height: float = DEFAULT_CAMERA_HEIGHT, shears=(-MAX_SHEAR_M, 0.0, MAX_SHEAR_M)) -> float:
  """Margin when the main input comes from the narrow camera and the extra input from the wide camera."""
  nk, ns = _cam(MICI_CAMERAS.narrow_road)
  wk, ws = _cam(MICI_CAMERAS.wide_road)
  vals = []
  for s in shears:
    vals.append(warp_margin_px(rpy, nk, ns, False, s, height, medmodel_intrinsics))
    vals.append(warp_margin_px(rpy, wk, ws, True, s, height, sbigmodel_intrinsics))
  return min(vals)


def wide_path_margin(rpy, height: float = DEFAULT_CAMERA_HEIGHT, shears=(-MAX_SHEAR_M, 0.0, MAX_SHEAR_M)) -> float:
  """Margin when both inputs come from the wide camera (wide-camera fallback)."""
  wk, ws = _cam(MICI_CAMERAS.wide_road)
  vals = []
  for s in shears:
    vals.append(warp_margin_px(rpy, wk, ws, False, s, height, medmodel_intrinsics))
    vals.append(warp_margin_px(rpy, wk, ws, True, s, height, sbigmodel_intrinsics))
  return min(vals)


def _finite_rpy(rpy) -> np.ndarray | None:
  try:
    r = np.asarray(rpy, dtype=float).reshape(3)
  except Exception:
    return None
  return r if np.all(np.isfinite(r)) else None


def select_main_camera(rpy, height: float = DEFAULT_CAMERA_HEIGHT, currently_wide: bool = False,
                       hysteresis_px: float = 6.0) -> str:
  """Return 'narrow' or 'wide' for the main model input. Prefers narrow (higher angular resolution)."""
  r = _finite_rpy(rpy)
  if r is None:
    return "narrow"
  nm = narrow_path_margin(r, height)
  if currently_wide:
    # stay on wide until narrow is comfortably valid again
    return "narrow" if nm >= MIN_MARGIN_PX + hysteresis_px else "wide"
  return "narrow" if nm >= MIN_MARGIN_PX else "wide"


def mount_supported(rpy, height: float = DEFAULT_CAMERA_HEIGHT, margin_px: float = MIN_MARGIN_PX) -> bool:
  r = _finite_rpy(rpy)
  if r is None:
    return False
  return max(narrow_path_margin(r, height), wide_path_margin(r, height)) >= margin_px


def wide_fallback_euler(rpy, wide_from_device_euler) -> np.ndarray:
  """Calibration euler for the wide camera: wide_from_device @ device_from_calib (as in augmented_road_view)."""
  r = _finite_rpy(rpy)
  if r is None:
    return np.zeros(3)
  try:
    wd = np.asarray(wide_from_device_euler, dtype=float).reshape(3)
    if not np.all(np.isfinite(wd)):
      wd = np.zeros(3)
  except Exception:
    wd = np.zeros(3)
  return np.asarray(euler_from_rot(rot_from_euler(wd) @ rot_from_euler(r)), dtype=float)


@lru_cache(maxsize=8)
def axis_limits_deg(roll_deg: float = 0.0, height: float = DEFAULT_CAMERA_HEIGHT) -> dict[str, tuple[float, float]]:
  """Axis-aligned pitch/yaw limits (other axis zero) of the extended envelope, for reporting."""
  out = {}
  roll = math.radians(roll_deg)
  for axis, name in ((1, "pitch"), (2, "yaw")):
    good = []
    for v in np.arange(-45.0, 45.0, 0.25):
      e = [roll, 0.0, 0.0]
      e[axis] = math.radians(v)
      if mount_supported(e, height):
        good.append(float(v))
    out[name] = (min(good), max(good)) if good else (0.0, 0.0)
  return out
