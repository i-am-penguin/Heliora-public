"""Camera-geometry range and lateral offset for detector boxes."""
from __future__ import annotations

import math

# comma four road / wide nominal geometry
ROAD_FOV_DEG = 40.0
WIDE_FOV_DEG = 120.0
DEFAULT_HEIGHT_M = 1.22
DEFAULT_PITCH_RAD = 0.0
MIN_RANGE_M = 1.5
MAX_RANGE_M = 140.0


def focal_px(width: int, fov_deg: float) -> float:
  return (0.5 * float(width)) / max(1e-3, math.tan(math.radians(fov_deg) * 0.5))


def box_to_range_bearing(box_xyxy: tuple[float, float, float, float],
                         image_w: int, image_h: int,
                         fov_deg: float,
                         camera_height_m: float = DEFAULT_HEIGHT_M,
                         pitch_rad: float = DEFAULT_PITCH_RAD) -> tuple[float, float]:
  """Return (dRel_m, yRel_m) from a pixel box using a flat-ground pinhole model.

  yRel uses openpilot sign: positive = left of camera axis.
  """
  x1, _y1, x2, y2 = box_xyxy
  u = 0.5 * (x1 + x2)
  v = y2  # contact point with the ground
  fx = focal_px(image_w, fov_deg)
  fy = fx
  cx = 0.5 * image_w
  cy = 0.5 * image_h
  # Pixel ray pitch: image +v is down, vehicle +pitch is nose-up.
  ray_pitch = math.atan2(v - cy, fy) + float(pitch_rad)
  height = max(0.4, float(camera_height_m))
  if ray_pitch <= 0.02:
    d_rel = MAX_RANGE_M
  else:
    d_rel = height / math.tan(ray_pitch)
  d_rel = float(min(MAX_RANGE_M, max(MIN_RANGE_M, d_rel)))
  # Image +u is right; openpilot yRel + is left.
  y_rel = -d_rel * math.tan(math.atan2(u - cx, fx))
  return d_rel, float(y_rel)


def closing_speed(prev_d: float | None, d_rel: float, dt: float, v_ego: float) -> float:
  if prev_d is None or dt <= 1e-3:
    return max(0.0, float(v_ego))
  v_rel = (float(d_rel) - float(prev_d)) / dt
  return float(max(0.0, v_ego + v_rel))
