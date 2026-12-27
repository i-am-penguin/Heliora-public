"""
End-to-end side/rear perception runtime: detect -> calibrate to 3D -> track.

Designed for the tap-box Jetson (TensorRT/ONNX) and for CPU sim / unit tests.
"""
from __future__ import annotations

import time
import numpy as np

from openpilot.system.heliora_multicam.calibration import MultiCamCalibrationBank
from openpilot.system.heliora_multicam.detector import YoloxNanoDetector
from openpilot.system.heliora_multicam.perception import (
  RawBBoxDetection,
  SideVehicleTracker,
  build_side_lane_observation,
  detect_repeater_lane_marking_cpu,
)
from tools.heliora_tapbox.cameras import TeslaCameraId
from tools.heliora_tapbox.protocol import PerceptionPacket, SideLaneObservation

SIDE_DRIVE_CAMERAS = (
  TeslaCameraId.REPEATER_LEFT,
  TeslaCameraId.REPEATER_RIGHT,
  TeslaCameraId.PILLAR_LEFT,
  TeslaCameraId.PILLAR_RIGHT,
  TeslaCameraId.REAR,
  TeslaCameraId.FRONT_WIDE,  # early cut-in before comma 40 deg road camera
)


def frame_to_bgr(data: bytes, width: int, height: int, pixel_format: int) -> np.ndarray:
  arr = np.frombuffer(data, dtype=np.uint8)
  if pixel_format == 3:  # GRAY8
    gray = arr.reshape((height, width))
    return np.stack([gray, gray, gray], axis=-1)
  if pixel_format == 4:  # RGB24
    rgb = arr.reshape((height, width, 3))
    return rgb[:, :, ::-1].copy()
  # Best-effort grayscale fallback
  if arr.size == height * width:
    gray = arr.reshape((height, width))
    return np.stack([gray, gray, gray], axis=-1)
  raise ValueError(f"Unsupported pixel format {pixel_format} for {width}x{height}")


class SidePerceptionRuntime:
  def __init__(self, detector: YoloxNanoDetector | None = None) -> None:
    self.detector = detector or YoloxNanoDetector()
    self.tracker = SideVehicleTracker()
    self.bank = MultiCamCalibrationBank()
    self.seq_id = 0

  def process_images(
    self,
    images: dict[int, np.ndarray],
    now_s: float | None = None,
    detections: list[RawBBoxDetection] | None = None,
  ) -> PerceptionPacket:
    now = time.monotonic() if now_s is None else float(now_s)
    dets = list(detections) if detections is not None else []
    if detections is None:
      for cam_id, img in images.items():
        dets.extend(self.detector.detect(img, int(cam_id)))

    tracks = self.tracker.update(dets, self.bank, now_s=now)

    left_y, left_c = None, 0.0
    right_y, right_c = None, 0.0
    if int(TeslaCameraId.REPEATER_LEFT) in images:
      gray = images[int(TeslaCameraId.REPEATER_LEFT)]
      if gray.ndim == 3:
        gray = gray.mean(axis=2).astype(np.uint8)
      left_y, left_c = detect_repeater_lane_marking_cpu(gray, TeslaCameraId.REPEATER_LEFT, self.bank)
    if int(TeslaCameraId.REPEATER_RIGHT) in images:
      gray = images[int(TeslaCameraId.REPEATER_RIGHT)]
      if gray.ndim == 3:
        gray = gray.mean(axis=2).astype(np.uint8)
      right_y, right_c = detect_repeater_lane_marking_cpu(gray, TeslaCameraId.REPEATER_RIGHT, self.bank)
    lanes = build_side_lane_observation(left_y, left_c, right_y, right_c) if (left_y or right_y) else SideLaneObservation()

    self.seq_id += 1
    model_name = "heliora_yolox_nano" if self.detector.available else "no_detector"
    return PerceptionPacket(
      seq_id=self.seq_id,
      capture_ts_ns=int(now * 1e9),
      vehicles=tracks,
      lanes=lanes,
      model_name=model_name,
    )
