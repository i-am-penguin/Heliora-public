"""The parts of the camera pictures that the object detector looks at.

A person 50 m away is 39 pixels tall in the comma four's road camera. Shrinking the whole frame into the model used to leave
12 of them, which is too few to find anyone. So the model gets a wide, low picture around the horizon instead: one view at the
camera's own resolution for far away, and one of the whole width for nearby.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from openpilot.selfdrive.controls.lib.heliora_detector.tracker import FAST_V, wide_camera_turn
from openpilot.selfdrive.controls.lib.heliora_detector.yolox import VIEW_H, VIEW_W

COMMA_FOUR_FOCAL_PX = 1141.5  # road camera
EDGE_PX = 2.0
MAX_SAMPLES = 3  # per side of a view pixel


@dataclass(frozen=True)
class View:
  name: str
  camera: str  # as in HelioraObjectTracks.Camera
  focal: float  # px in the view
  rows_above_horizon: int


FAR = View("far", "road", COMMA_FOUR_FOCAL_PX, 90)  # 31 degrees wide, sees the road from 8 m on
NEAR = View("near", "road", COMMA_FOUR_FOCAL_PX / 2.1, 90)  # 61 degrees
WIDE = View("wide", "wideRoad", 202.5, 90)  # 115 degrees


def view_for_turn(frame: int, v_ego: float) -> View:
  """The views take turns. Driving fast: far, near, far, wide. Slowly: far, wide, near, wide."""
  if wide_camera_turn(frame, v_ego):
    return WIDE
  return NEAR if frame % 4 == (1 if v_ego > FAST_V else 2) else FAR


@dataclass(frozen=True)
class Cut:
  """Where a view was cut out: frame pixel = corner + step * view pixel."""
  image: np.ndarray
  left: float
  top: float
  step: float

  def to_frame(self, box: tuple[float, float, float, float]) -> tuple[float, float, float, float]:
    x1, y1, x2, y2 = box
    return self.left + self.step * x1, self.top + self.step * y1, self.left + self.step * x2, self.top + self.step * y2


def cut_off(view: View, box: tuple[float, float, float, float]) -> bool:
  """Whether only a part of it is in the far view. Its distance would be wrong, and the other views have all of it."""
  return view is FAR and (box[0] < EDGE_PX or box[2] > VIEW_W - EDGE_PX or box[3] > VIEW_H - EDGE_PX)


def cut_view(buf, view: View, horizon: tuple[float, float], focal: float) -> Cut:
  """Cut a view (BGR) out of an NV12 camera buffer. ``horizon`` and ``focal`` are in frame pixels. Outside the frame is grey."""
  step = focal / view.focal
  left = horizon[0] - step * VIEW_W / 2
  top = horizon[1] - step * view.rows_above_horizon
  data = np.frombuffer(buf.data, dtype=np.uint8)
  rows, cols = top + step * np.arange(VIEW_H), left + step * np.arange(VIEW_W)

  # Average a few camera pixels when shrinking, or thin and far away things come and go
  n = int(np.clip(round(step), 1, MAX_SAMPLES))
  offsets = (np.arange(n) - (n - 1) / 2) * step / n
  y = np.zeros((VIEW_H, VIEW_W), np.uint16)
  for dy in offsets:
    r = np.clip(np.round(rows + dy).astype(int), 0, buf.height - 1)[:, None] * buf.stride
    for dx in offsets:
      y += data[r + np.clip(np.round(cols + dx).astype(int), 0, buf.width - 1)[None]]
  luma = y.astype(np.float32) / (n * n)

  r, c = np.round(rows).astype(int), np.round(cols).astype(int)
  outside = ((r < 0) | (r >= buf.height))[:, None] | ((c < 0) | (c >= buf.width))[None]
  r, c = np.clip(r, 0, buf.height - 1), np.clip(c, 0, buf.width - 1)
  uv = buf.uv_offset + (r[:, None] // 2) * buf.stride + (c[None] // 2) * 2
  u, v = data[uv].astype(np.float32) - 128.0, data[uv + 1].astype(np.float32) - 128.0
  bgr = np.stack([luma + 1.772 * u, luma - 0.344 * u - 0.714 * v, luma + 1.402 * v], axis=-1)
  bgr[outside] = 114.0
  return Cut(np.clip(bgr, 0, 255).astype(np.uint8), left, top, step)
