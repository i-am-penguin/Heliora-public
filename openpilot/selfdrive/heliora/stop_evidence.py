"""Decides how far a traffic light or stop sign reading can be trusted, before anything brakes for it."""
from __future__ import annotations

import math
from collections import deque

from openpilot.selfdrive.heliora.fsd_parity import CAMERA_STOP_BRAKE, STOP_LINE_HOLD_M, TL_GREEN, TL_NONE, TL_RED, TL_YELLOW

READ_PERIOD_S = 0.2  # lightd runs at 5 Hz
READ_STALE_S = 1.0
CONFIRM_WINDOW = 5
CONFIRM_READS = 3
DAS_FROZEN_M = 10.0
# A light is about 1 m tall, so past roughly 80 m it is under 10 px in the detector input.
CAMERA_STOP_MIN_M = 45.0
CAMERA_STOP_MAX_M = 80.0
MODEL_STOPPED_MS = 0.5


class CameraReadings:
  """Accepts a camera light or sign once 3 of the last 5 readings agree, and drops it when lightd stops writing."""

  def __init__(self) -> None:
    self.reads: deque[tuple[int, bool, bool]] = deque(maxlen=CONFIRM_WINDOW)
    self._stamp: int | None = None
    self._age_s = 0.0

  def reset(self) -> None:
    self.reads.clear()

  def update(self, dt: float, stamp: int | None, light: int, stop_sign: bool, give_way: bool) -> tuple[int, bool, bool]:
    """stamp changes with every write by lightd. Without one, a new reading is assumed every 0.2 s."""
    self._age_s += dt
    new = self._age_s >= READ_PERIOD_S - 1e-6 if stamp is None else stamp != self._stamp
    if new:
      # The first stamp may belong to a lightd that is already dead, so it only counts once it changes.
      if stamp is None or self._stamp is not None:
        self.reads.append((light, stop_sign, give_way))
      self._stamp = stamp
      self._age_s = 0.0
    elif self._age_s > READ_STALE_S:
      self.reads.clear()

    lights = [r[0] for r in self.reads]
    if lights.count(TL_RED) >= CONFIRM_READS:
      confirmed = TL_RED
    elif lights.count(TL_RED) + lights.count(TL_YELLOW) >= CONFIRM_READS:
      confirmed = TL_YELLOW
    else:
      confirmed = TL_GREEN if lights and lights[-1] == TL_GREEN else TL_NONE
    return confirmed, sum(r[1] for r in self.reads) >= CONFIRM_READS, sum(r[2] for r in self.reads) >= CONFIRM_READS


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


def model_stop_m(model) -> float:
  """Distance at which the driving model plans to stand still, inf if it does not plan to stop."""
  try:
    for x, v in zip(model.position.x, model.velocity.x, strict=True):
      if v < MODEL_STOPPED_MS:
        return float(x) if math.isfinite(x) else math.inf
  except (AttributeError, ValueError):
    pass
  return math.inf


class CameraStopLine:
  """Distance to a stop line that only the road camera saw, which gives no distance of its own."""

  def __init__(self) -> None:
    self.remaining_m = math.inf

  def update(self, dt: float, needed: bool, v_ego: float, model_stop: float) -> float:
    if not needed:
      self.remaining_m = math.inf
    elif math.isfinite(model_stop):
      self.remaining_m = max(0.5, model_stop + STOP_LINE_HOLD_M)
    elif not math.isfinite(self.remaining_m):
      comfortable = v_ego * v_ego / (2.0 * CAMERA_STOP_BRAKE) + STOP_LINE_HOLD_M
      self.remaining_m = min(CAMERA_STOP_MAX_M, max(CAMERA_STOP_MIN_M, comfortable))
    else:
      self.remaining_m = max(0.5, self.remaining_m - max(0.0, v_ego) * dt)
    return self.remaining_m
