"""Decides whether a Tesla stop line can be trusted, before anything brakes for it."""
from __future__ import annotations

import math

DAS_FROZEN_M = 10.0


class StopLineFreeze:
  """Spots a Tesla stop line whose distance stays the same while the car drives towards it."""

  def __init__(self) -> None:
    self._last_m = math.inf
    self._driven_m = 0.0

  def update(self, dt: float, v_ego: float, stop_line_m: float) -> bool:
    if stop_line_m != self._last_m or not math.isfinite(stop_line_m):
      self._driven_m = 0.0
    else:
      self._driven_m += max(0.0, v_ego) * dt
    self._last_m = stop_line_m
    return self._driven_m > DAS_FROZEN_M
