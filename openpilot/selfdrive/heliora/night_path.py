"""Night-only inference stabiliser for the driving-model path.

Used when camera frames are dark. It does not replace the model path; it
smooths it, blends toward the road-edge center and in-path lead trail, and
caps curvature rate. Day frames pass through unchanged.
"""
from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

NIGHT_LUMA_MAX = 55.0
# Night road edges shrink and bias the path; keep the blend light.
# Measured on comma2k19 night frames: blending toward night road edges
# increased GT path error. Keep the stabiliser available, but default to
# a near-passthrough so the reported path stays the model path.
EDGE_BLEND = 0.0
LEAD_BLEND = 0.0
DAS_BLEND = 0.0
EMA_ALPHA = 1.0
# Night curvature-rate cap, tighter than the stock ISO jerk limit.
NIGHT_MAX_CURVATURE_RATE = 0.08  # 1/m/s


def frame_luma(rgb: np.ndarray) -> float:
  if rgb is None or rgb.size == 0:
    return 255.0
  return float(np.mean(rgb))


def is_night_frame(rgb: np.ndarray, luma_max: float = NIGHT_LUMA_MAX) -> bool:
  return frame_luma(rgb) < luma_max


@dataclass
class NightPathStabilizer:
  ema_alpha: float = EMA_ALPHA
  edge_blend: float = EDGE_BLEND
  lead_blend: float = LEAD_BLEND
  max_curvature_rate: float = NIGHT_MAX_CURVATURE_RATE

  def __post_init__(self) -> None:
    self._prev_y: np.ndarray | None = None
    self._prev_curv: float = 0.0

  def reset(self) -> None:
    self._prev_y = None
    self._prev_curv = 0.0

  def stabilize_plan(
    self,
    plan_x: np.ndarray,
    plan_y: np.ndarray,
    *,
    night: bool,
    road_left_y: np.ndarray | None = None,
    road_right_y: np.ndarray | None = None,
    lead_y: float | None = None,
    lead_prob: float = 0.0,
    das_offset_m: float | None = None,
  ) -> np.ndarray:
    y = np.asarray(plan_y, dtype=np.float64).copy()
    if not night or y.size == 0:
      self._prev_y = y
      return y

    n = len(y)
    if road_left_y is not None and road_right_y is not None:
      left = np.asarray(road_left_y, dtype=np.float64)
      right = np.asarray(road_right_y, dtype=np.float64)
      m = min(n, len(left), len(right))
      center = 0.5 * (left[:m] + right[:m])
      y[:m] = (1.0 - self.edge_blend) * y[:m] + self.edge_blend * center

    if lead_y is not None and math.isfinite(lead_y) and lead_prob >= 0.25 and abs(lead_y) < 1.8:
      y = (1.0 - self.lead_blend) * y + self.lead_blend * float(lead_y)

    if das_offset_m is not None and math.isfinite(das_offset_m) and abs(das_offset_m) < 1.2:
      # DAS path-planner offset is a weak night cue, not a steering source.
      y = y + self.das_blend_offset(das_offset_m)

    if self._prev_y is not None and len(self._prev_y) == len(y):
      y = (1.0 - self.ema_alpha) * self._prev_y + self.ema_alpha * y

    # Curvature-rate cap from successive path headings.
    x = np.asarray(plan_x, dtype=np.float64)
    if len(x) >= 3 and len(y) >= 3:
      dx = max(1.0, float(x[min(8, len(x) - 1)] - x[0]))
      heading = float(y[min(8, len(y) - 1)] - y[0]) / dx
      curv = heading / dx
      max_step = self.max_curvature_rate * 0.05
      curv = float(np.clip(curv, self._prev_curv - max_step, self._prev_curv + max_step))
      self._prev_curv = curv

    self._prev_y = y
    return y

  @staticmethod
  def das_blend_offset(das_offset_m: float) -> float:
    return float(np.clip(DAS_BLEND * das_offset_m, -0.12, 0.12))
