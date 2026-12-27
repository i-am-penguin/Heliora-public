"""
Lightweight side/rear perception module (preferred runtime: Jetson Orin TensorRT FP16;
also runnable via ONNX Runtime / CPU fallback for bench testing).

Pretrained Model Registry & Licence Notes:
  - Vehicle detector (recommended): RT-DETR-R18 (Apache-2.0) or YOLOX-Nano (Apache-2.0)
    Note: Ultralytics YOLOv8/YOLOv11 weights are AGPL-3.0; prefer Apache-2.0 RT-DETR-R18
    or YOLOX-Nano for clean integration without copyleft obligations.
  - Lane detector (recommended): UFLD-v2 (MIT) or CLRNet (Apache-2.0) on repeater cameras.

Outputs:
  - SideVehicleTrack (lateral_gap_m, longitudinal_m, closing_speed_mps, lateral_closing_mps)
  - SideLaneObservation (wheel-level left/right lane lines in openpilot sign convention:
    y < 0 left, y > 0 right)
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import numpy as np

from openpilot.system.heliora_multicam.calibration import MultiCamCalibrationBank
from tools.heliora_tapbox.cameras import TeslaCameraId
from tools.heliora_tapbox.protocol import (
  SideLaneObservation,
  SideVehicleTrack,
)

EGO_HALF_WIDTH_M = 0.96  # Model Y body half-width (1.921 m / 2)

PRETRAINED_MODELS: dict[str, dict[str, str]] = {
  "rtdetr_r18": {
    "task": "adjacent_vehicle_detection",
    "license": "Apache-2.0",
    "input_shape": "1x3x640x640",
    "jetson_trt_fp16_ms": "4.2 ms (Orin NX) / 8.5 ms (Orin Nano Super)",
    "source": "lyuwenyu/RT-DETR (HuggingFace / PaddleDetection)",
  },
  "yolox_nano": {
    "task": "adjacent_vehicle_detection",
    "license": "Apache-2.0",
    "input_shape": "1x3x416x416",
    "jetson_trt_fp16_ms": "1.8 ms (Orin NX) / 3.4 ms (Orin Nano Super)",
    "source": "Megvii-BaseDetection/YOLOX",
  },
  "yolov11n": {
    "task": "adjacent_vehicle_detection",
    "license": "AGPL-3.0 (copyleft — use RT-DETR-R18 or YOLOX-Nano for permissive licensing)",
    "input_shape": "1x3x640x640",
    "jetson_trt_fp16_ms": "2.1 ms (Orin NX)",
    "source": "ultralytics/ultralytics",
  },
  "ufld_v2_resnet18": {
    "task": "repeater_lane_line_detection",
    "license": "MIT",
    "input_shape": "1x3x320x800",
    "jetson_trt_fp16_ms": "2.5 ms (Orin NX) / 4.8 ms (Orin Nano Super)",
    "source": "cfzd/Ultra-Fast-Lane-Detection-v2",
  },
  "clrnet_resnet18": {
    "task": "repeater_lane_line_detection",
    "license": "Apache-2.0",
    "input_shape": "1x3x320x800",
    "jetson_trt_fp16_ms": "3.1 ms (Orin NX)",
    "source": "Turoad/CLRNet",
  },
}


@dataclass(frozen=True)
class RawBBoxDetection:
  """2D image bounding box from vehicle detector."""
  cam_id: int
  x1: float
  y1: float
  x2: float
  y2: float
  score: float
  cls_name: str = "car"


@dataclass
class _TrackedObject:
  track_id: int
  side: str
  x_m: float
  gap_m: float
  vx_mps: float
  vgap_mps: float
  conf: float
  last_t: float
  source_cam_id: int


class SideVehicleTracker:
  """
  Lightweight constant-velocity alpha-beta tracker per side that turns 2D camera
  detections into metric lateral gap and closing speed in vehicle coordinates.
  """

  def __init__(self, max_age_s: float = 0.25, alpha: float = 0.55, beta: float = 0.25) -> None:
    self.max_age_s = float(max_age_s)
    self.alpha = float(alpha)
    self.beta = float(beta)
    self._next_id = 1
    self._tracks: dict[int, _TrackedObject] = {}

  def update(
    self,
    detections: list[RawBBoxDetection],
    calibrators: MultiCamCalibrationBank,
    now_s: float,
    min_score: float = 0.35,
  ) -> tuple[SideVehicleTrack, ...]:
    # Expire stale tracks
    stale_ids = [tid for tid, tr in self._tracks.items() if (now_s - tr.last_t) > self.max_age_s]
    for tid in stale_ids:
      del self._tracks[tid]

    for det in detections:
      if det.score < min_score:
        continue
      cal = calibrators.get(det.cam_id)
      # Bottom-center of bounding box approximates road contact point
      u_bc = 0.5 * (det.x1 + det.x2)
      v_bc = det.y2
      pt = cal.pixel_to_ground(u_bc, v_bc)
      if pt is None:
        continue
      x_m, y_iso_left_m = pt
      # Determine side and clear lateral gap from ego body side
      # Assume typical adjacent vehicle half-width ~0.95 m
      adj_half_w = 0.95
      if det.cam_id == int(TeslaCameraId.REAR):
        if y_iso_left_m > 1.2:
          side = "rear_left"
        elif y_iso_left_m < -1.2:
          side = "rear_right"
        else:
          side = "rear_center"
        gap_m = max(0.0, abs(y_iso_left_m) - EGO_HALF_WIDTH_M - adj_half_w)
      elif y_iso_left_m >= 0.0:
        side = "left" if x_m >= -8.0 else "rear_left"
        gap_m = max(0.0, y_iso_left_m - EGO_HALF_WIDTH_M - adj_half_w)
      else:
        side = "right" if x_m >= -8.0 else "rear_right"
        gap_m = max(0.0, (-y_iso_left_m) - EGO_HALF_WIDTH_M - adj_half_w)

      # Nearest-neighbor association on same side
      best_tid = None
      best_dist = 4.0
      for tid, tr in self._tracks.items():
        if tr.side != side:
          continue
        d = math.hypot(tr.x_m - x_m, tr.gap_m - gap_m)
        if d < best_dist:
          best_dist = d
          best_tid = tid

      if best_tid is None:
        tid = self._next_id
        self._next_id += 1
        self._tracks[tid] = _TrackedObject(
          track_id=tid,
          side=side,
          x_m=x_m,
          gap_m=gap_m,
          vx_mps=0.0,
          vgap_mps=0.0,
          conf=float(det.score),
          last_t=now_s,
          source_cam_id=det.cam_id,
        )
      else:
        tr = self._tracks[best_tid]
        dt = max(1e-3, now_s - tr.last_t)
        # Predict
        x_pred = tr.x_m + tr.vx_mps * dt
        g_pred = tr.gap_m + tr.vgap_mps * dt
        # Residual
        rx = x_m - x_pred
        rg = gap_m - g_pred
        tr.x_m = x_pred + self.alpha * rx
        tr.gap_m = max(0.0, g_pred + self.alpha * rg)
        tr.vx_mps = tr.vx_mps + (self.beta / dt) * rx
        tr.vgap_mps = tr.vgap_mps + (self.beta / dt) * rg
        tr.conf = 0.7 * tr.conf + 0.3 * float(det.score)
        tr.last_t = now_s
        tr.source_cam_id = det.cam_id

    out: list[SideVehicleTrack] = []
    for tr in self._tracks.values():
      # closing_speed_mps > 0 means vehicle is approaching ego longitudinally:
      # if behind (x < 0), vx > 0 is closing; if ahead (x > 0), vx < 0 is closing.
      closing_long = tr.vx_mps if tr.x_m < 0.0 else -tr.vx_mps
      # lateral_closing_mps > 0 means lateral gap is shrinking (vgap < 0)
      closing_lat = -tr.vgap_mps
      out.append(SideVehicleTrack(
        track_id=tr.track_id,
        side=tr.side,
        lateral_gap_m=float(tr.gap_m),
        longitudinal_m=float(tr.x_m),
        closing_speed_mps=float(closing_long),
        lateral_closing_mps=float(closing_lat),
        confidence=float(np.clip(tr.conf, 0.0, 1.0)),
        source_cam_id=tr.source_cam_id,
      ))
    return tuple(out)


def detect_repeater_lane_marking_cpu(
  gray_img: np.ndarray,
  cam_id: TeslaCameraId,
  calibrators: MultiCamCalibrationBank,
) -> tuple[float | None, float]:
  """
  Lightweight CPU fallback lane-marking peak detector for repeater cameras.
  In production on Jetson, replace with UFLD-v2 (MIT) / CLRNet (Apache-2.0) TensorRT.
  Returns (lane_y_openpilot_m, confidence), where openpilot convention is y<0 left, y>0 right.
  """
  if gray_img.ndim != 2 or gray_img.size == 0:
    return None, 0.0
  h, w = gray_img.shape
  roi = gray_img[int(h * 0.55):int(h * 0.90), :]
  if roi.size == 0:
    return None, 0.0
  col_profile = roi.mean(axis=0)
  peak_u = int(np.argmax(col_profile))
  peak_val = float(col_profile[peak_u])
  bg_val = float(np.median(col_profile))
  contrast = peak_val - bg_val
  if contrast < 35.0:
    return None, 0.0

  v_mid = int(h * 0.72)
  pt = calibrators.get(cam_id).pixel_to_ground(float(peak_u), float(v_mid))
  if pt is None:
    return None, 0.0
  _, y_iso_left = pt
  # Convert ISO (+left) -> openpilot (+right)
  y_op = -y_iso_left
  conf = float(np.clip((contrast - 35.0) / 140.0, 0.1, 0.95))
  return float(y_op), conf


def build_side_lane_observation(
  left_y_op: float | None,
  left_conf: float,
  right_y_op: float | None,
  right_conf: float,
  source_cam_ids: tuple[int, ...] = (int(TeslaCameraId.REPEATER_LEFT), int(TeslaCameraId.REPEATER_RIGHT)),
) -> SideLaneObservation:
  width = None
  if left_y_op is not None and right_y_op is not None:
    w = float(right_y_op - left_y_op)
    if 2.0 <= w <= 5.5:
      width = w
  return SideLaneObservation(
    left_lane_y_m=left_y_op,
    left_lane_conf=float(np.clip(left_conf, 0.0, 1.0)),
    right_lane_y_m=right_y_op,
    right_lane_conf=float(np.clip(right_conf, 0.0, 1.0)),
    lane_width_m=width,
    source_cam_ids=source_cam_ids,
  )
