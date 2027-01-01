"""Decides whether a Tesla stop line can be trusted, before anything brakes for it."""
from __future__ import annotations

import math

PROOF_M = 5.0  # drive this far with a distance that fits, before believing it
MAX_MISS_M = 5.0  # how far a new distance may be from where the line should be by now
MAX_MISS_RATIO = 0.1  # or this part of the distance. On recorded drives the spread was 0.3 to 3 m, from up to 249 m away
FROZEN_M = 10.0  # the same distance after driving this far means that the message has stopped
STANDING_V = 1.0  # m/s. A car that stands at a line can't prove it by driving
STANDING_M = 15.0
COAST_S = 1.5  # keep a proven line this long while it is missing


class StopLine:
  """Follows the distance to Tesla's stop line, which has to shrink by as much as the car drives.

  Returns the distance from now on, or infinity while there is no line or it has not proven itself.
  """

  def __init__(self) -> None:
    self.reset()

  def reset(self) -> None:
    self._line_m = math.inf  # where it should be by now
    self._last_m = math.inf  # the last message
    self._proven_m = 0.0  # driven while it fitted
    self._same_m = 0.0  # driven since the last message that was different
    self._missing_s = 0.0

  def update(self, dt: float, v_ego: float, seen_m: float) -> float:
    driven = max(0.0, v_ego) * dt
    self._line_m -= driven
    if not math.isfinite(seen_m) or seen_m <= 0.0:
      return self._without(dt)

    self._same_m = self._same_m + driven if seen_m == self._last_m else 0.0
    new, self._last_m = self._same_m == 0.0, seen_m
    if self.frozen:
      self._line_m, self._proven_m = math.inf, 0.0
      return math.inf
    if not new and self._missing_s > 0.0:
      return self._without(dt)  # still the message that didn't fit
    if new and abs(seen_m - self._line_m) > max(MAX_MISS_M, MAX_MISS_RATIO * seen_m):
      if self._proven_m >= PROOF_M and self._missing_s < COAST_S:
        return self._without(dt)  # one wrong message doesn't move a line that was there all the time
      self._line_m, self._proven_m = seen_m, 0.0
    elif new:
      self._line_m += 0.5 * (seen_m - self._line_m)
    self._proven_m += driven
    self._missing_s = 0.0
    if v_ego < STANDING_V and seen_m < STANDING_M:
      return seen_m
    return self._trusted()

  @property
  def frozen(self) -> bool:
    """The distance no longer follows the car, so DAS_road has stopped arriving."""
    return self._same_m > FROZEN_M

  def _trusted(self) -> float:
    return max(0.0, self._line_m) if self._proven_m >= PROOF_M else math.inf

  def _without(self, dt: float) -> float:
    self._missing_s += dt
    if self._missing_s > COAST_S:
      self.reset()
      return math.inf
    return self._trusted()
