"""Where the things in the detector's boxes are, from the calibrated camera and a flat road."""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from openpilot.common.transformations.camera import CameraConfig, view_frame_from_device_frame
from openpilot.common.transformations.orientation import rot_from_euler
from openpilot.selfdrive.controls.lib.heliora_detector.yolox import Detection

MIN_RANGE_M = 1.5
MAX_RANGE_M = 140.0

# Noise of one look, measured on recorded drives with tools/heliora_object_det/evaluate.py.
BOTTOM_STD_RAD = 0.007  # of the angle down to where the object meets the road: box, nodding of the car and slope of the road
SIDE_STD_RAD = 0.003
SIDE_STD_M = 0.25  # the middle of the box isn't the middle of the object, which matters close by
# People are all about as tall, and so are cars, so their height in the picture tells their distance too, and far away it does so better.
# COCO class: meters, and how much they differ (of the height). Children are the reason that this is not smaller for people.
KNOWN_HEIGHT = {0: (1.75, 0.13), 2: (1.66, 0.13)}
OVERHANG_M, OVERHANG_STD_M = 1.0, 0.7  # from the bumper of a vehicle to where its wheels stand on the road
HEIGHT_STD_RAD = 0.0025  # of the height in the picture
FLAT_M = 0.5  # no vehicle is this low


@dataclass(frozen=True)
class Position:
  """Meters from the camera. ``left`` is positive to the left, as in radarState."""
  ahead: float
  left: float
  ahead_std: float
  left_std: float


@dataclass(frozen=True)
class RoadCamera:
  """One of the comma's cameras as it is mounted in this car."""
  config: CameraConfig
  rpy: tuple[float, float, float]  # extrinsicsCalibration.rpyCalib
  height: float
  from_device: tuple[float, float, float] = (0.0, 0.0, 0.0)  # extrinsicsCalibration.wideFromDeviceEuler for the wide camera

  @property
  def _view_from_road(self) -> np.ndarray:
    return view_frame_from_device_frame @ rot_from_euler(self.from_device) @ rot_from_euler(self.rpy)

  @property
  def horizon(self) -> tuple[float, float]:
    """The frame pixel that the car is heading for."""
    x, y, z = self.config.intrinsics @ self._view_from_road[:, 0]
    return x / z, y / z

  def direction(self, x: float, y: float) -> tuple[float, float]:
    """How far ahead and to the right the ray through a frame pixel goes, per meter along the camera's axis."""
    focal = self.config.focal_length
    ahead, right, _ = self._view_from_road.T @ np.array([(x - self.config.width / 2) / focal, (y - self.config.height / 2) / focal, 1.0])
    return max(ahead, 1e-3), right

  def locate(self, det: Detection, box: tuple[float, float, float, float] | None = None) -> Position:
    """``box`` is in frame pixels, and only needed if the detection's own is not."""
    x1, y1, x2, y2 = box or det.box
    focal = self.config.focal_length
    in_view = np.array([((x1 + x2) / 2 - self.config.width / 2) / focal, (y2 - self.config.height / 2) / focal, 1.0])
    ahead, right, down = self._view_from_road.T @ in_view
    ahead = max(ahead, 1e-3)
    bearing = right / ahead

    # Work with 1 / distance, in which both errors are even. It may come out at zero or below for something past the horizon.
    inverse, var = down / ahead / self.height, (BOTTOM_STD_RAD / self.height) ** 2
    if det.coco_class in KNOWN_HEIGHT:
      height, differ = KNOWN_HEIGHT[det.coco_class]
      other = max((y2 - y1) / focal, 1e-4) / height
      other_var = (differ * other) ** 2 + (HEIGHT_STD_RAD / height) ** 2
      inverse, var = (inverse * other_var + other * var) / (var + other_var), var * other_var / (var + other_var)
    behind, behind_std = (OVERHANG_M, OVERHANG_STD_M) if det.cls == "vehicle" else (0.0, 0.0)
    d = float(np.clip(1.0 / max(inverse, 1e-4) - behind, MIN_RANGE_M, MAX_RANGE_M))
    d_std = min(math.hypot(math.sqrt(var) * d * d, behind_std), 0.5 * d)
    return Position(d, float(-bearing * d), d_std, math.hypot(SIDE_STD_M, SIDE_STD_RAD * d, bearing * d_std))

  def painted(self, det: Detection, box: tuple[float, float, float, float] | None = None) -> bool:
    """Whether a "vehicle" is so low that it can only be paint. The detector takes large letters on the road for cars."""
    x1, y1, x2, y2 = box or det.box
    x, y = (x1 + x2) / 2 - self.config.width / 2, self.config.height / 2
    top, bottom = ((self._view_from_road.T @ np.array([x, v - y, self.config.focal_length])) for v in (y1, y2))
    down = bottom[2] / max(bottom[0], 1e-3)
    return bool(det.cls == "vehicle" and down > 0.0 and (down - top[2] / max(top[0], 1e-3)) * self.height < FLAT_M * down)


def closing_speed(prev_d: float | None, d_rel: float, dt: float, v_ego: float) -> float:
  if prev_d is None or dt <= 1e-3:
    return max(0.0, float(v_ego))
  v_rel = (float(d_rel) - float(prev_d)) / dt
  return float(max(0.0, v_ego + v_rel))
