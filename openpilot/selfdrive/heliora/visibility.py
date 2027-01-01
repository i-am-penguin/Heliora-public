"""How well the road camera sees, from how much contrast is left around the horizon. No model, no color, no training.

Fog, dust, spray, glare and a dirty lens all do the same to a picture: they lay a bright or blurred veil over it. What is
far away loses its contrast first, and at the horizon even an empty desert road has some: the line between ground and sky.
Night does not matter, because contrast is relative to how bright the picture is.
"""
from __future__ import annotations

import math
from enum import IntEnum

import numpy as np

FOCAL = 375.0  # pixels, of the small picture that the numbers below are for
BLOCK = 16  # pixels, 2.4 degrees
BLOCKS = (4, 24)
ROWS_ABOVE = 45  # of the 64, so the band reaches from 7 degrees above the horizon to 3 below
DARK = 10.0  # keeps the noise of a black picture from counting as contrast

LOOK_HZ = 2.0


class View(IntEnum):
  good = 0
  poor = 1
  very_poor = 2


CAP_KPH = {View.good: math.inf, View.poor: 80.0, View.very_poor: 60.0}


# Contrast, see tools/heliora_sim/visibility_eval.py
POOR = 0.08  # about 300 m in fog
VERY_POOR = 0.03  # about 100 m
GOOD_AGAIN = 0.11

POOR_S = 8.0  # a tunnel, a bridge or the sun in a bend are over sooner
VERY_POOR_S = 4.0
GOOD_S = 10.0
AGREE = 0.8  # of the looks in that time
MIN_SPEED = 40 / 3.6  # below this there is no need to slow down, and walls and trucks fill the picture
MIN_LEAD_M = 25.0  # the back of a truck has no contrast either
ALERT_S = 4.0  # then the line at the bottom of the screen is enough


def horizon_contrast(y: np.ndarray, horizon: tuple[float, float], focal: float) -> float | None:
  """From 0, a grey wall, to about 0.5. y: the brightness of the frame. None when the horizon is not in the picture."""
  step = max(1, round(focal / FOCAL))
  height, width = BLOCKS[0] * BLOCK, BLOCKS[1] * BLOCK
  top, left = round(horizon[1]) - ROWS_ABOVE * step, round(horizon[0]) - width // 2 * step
  left = min(max(0, left), y.shape[1] - width * step)
  if top < 0 or left < 0 or top + height * step > y.shape[0]:
    return None
  band = y[top:top + height * step, left:left + width * step]
  small = band.reshape(height, step, width, step).mean(axis=(1, 3), dtype=np.float32)
  blocks = small.reshape(BLOCKS[0], BLOCK, BLOCKS[1], BLOCK).swapaxes(1, 2).reshape(-1, BLOCK * BLOCK)
  blocks.sort(axis=1)
  low, high = blocks[:, int(0.05 * BLOCK ** 2)], blocks[:, int(0.95 * BLOCK ** 2)]
  return float(np.mean((high - low) / (high + low + DARK)))


class VisibilityTracker:
  """Only what lasts counts. It takes seconds to call the view poor, and longer to call it good again."""

  def __init__(self) -> None:
    self.reset()

  def reset(self) -> None:
    self.view = View.good
    self._looks: list[tuple[float, float]] = []

  def _lasted(self, seconds: float, test) -> bool:
    now = self._looks[-1][0]
    looks = [test(c) for t, c in self._looks if t > now - seconds]
    return len(looks) >= AGREE * seconds * LOOK_HZ and sum(looks) >= AGREE * len(looks)

  def update(self, contrast: float | None, v_ego: float, lead_m: float, t: float) -> View:
    if contrast is None or v_ego < MIN_SPEED or lead_m < MIN_LEAD_M:
      return self.view  # no opinion, so nothing changes
    self._looks = [(at, c) for at, c in self._looks if t - at < GOOD_S] + [(t, contrast)]
    if self._lasted(VERY_POOR_S, lambda c: c < VERY_POOR):
      self.view = View.very_poor
    elif self.view == View.good and self._lasted(POOR_S, lambda c: c < POOR):
      self.view = View.poor
    elif self.view == View.very_poor and self._lasted(GOOD_S, lambda c: c > POOR):
      self.view = View.poor
    elif self.view == View.poor and self._lasted(GOOD_S, lambda c: c > GOOD_AGAIN):
      self.view = View.good
    return self.view


class ViewAlert:
  """Warns the driver once when the view gets worse, or when they engage while it is poor."""

  def __init__(self, dt: float):
    self.dt = dt
    self._warned = View.good
    self._left_s = 0.0

  def update(self, view: View, active: bool) -> bool:
    if not active or view == View.good:
      self._warned, self._left_s = View.good, 0.0
      return False
    if view > self._warned:
      self._left_s = ALERT_S
    self._warned = view
    self._left_s -= self.dt
    return self._left_s > 0.0
