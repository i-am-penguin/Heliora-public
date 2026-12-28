"""
Roundabouts in right-hand traffic, as the UAE drives them.

Traffic circulates counter-clockwise, so it reaches the entry from the left and has priority
(Federal Decree-Law No. 14 of 2024, Art. 6). Once inside, the ego has that priority itself and must
not stop for cars that are still waiting to enter.

Map points only say that a roundabout is near. They cannot tell a road that leads into it from a
flyover above it, so the approach has to look right first and map data alone never brakes hard. For
the same reason FSDRuntime only applies the braking when HelioraUAERoundaboutYield is on. Yielding
needs tracks from the object detector. Without it the driver has to judge the gap.
"""
from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field
from enum import StrEnum
from collections.abc import Iterable
from typing import Any

from openpilot.selfdrive.heliora.uae_rules import RoundaboutActor, evaluate_roundabout_yield

ENTRY_SPEED_MS = 25.0 / 3.6
APPROACH_DECEL = 1.0
APPROACH_DECEL_MAX = 1.5
YIELD_ZONE_M = 35.0
YIELD_DECEL_MAX = 3.0
STOP_SHORT_M = 2.0
CLEAR_HOLD_S = 1.5            # the gap has to stay open this long before moving off

MAX_APPROACH_MS = 90.0 / 3.6   # faster than this is a main road passing by
MAX_POSTED_KPH = 80.0
HEADING_WINDOW_M = 20.0
MIN_CLOSING_RATIO = 0.75       # share of the distance driven that goes towards the roundabout
LEAVING_M = 15.0

MIN_ACTOR_PROB = 0.55
EGO_LANE_HALF_M = 2.5


class Phase(StrEnum):
  NONE = "none"
  APPROACH = "approach"
  YIELD = "yield"
  INSIDE = "inside"
  LEAVING = "leaving"


@dataclass(frozen=True)
class RoundaboutAdvice:
  phase: Phase = Phase.NONE
  a_max: float = float("inf")  # ceiling on acceleration
  should_stop: bool = False
  advisory: str = ""


def actors_from_tracks(object_tracks: Any) -> list[RoundaboutActor]:
  """Vehicles and cyclists that could be circulating. Leads and parallel traffic are left out."""
  if object_tracks is None or not object_tracks.available:
    return []
  out = []
  for tr in object_tracks.tracks:
    if tr.occluded or tr.prob < MIN_ACTOR_PROB or str(getattr(tr, "class")) not in ("vehicle", "cyclist"):
      continue
    if tr.yRel <= EGO_LANE_HALF_M or (tr.vLead > 3.0 and abs(tr.vLat) < 1.0):
      continue
    out.append(RoundaboutActor(x_m=tr.dRel, y_m=tr.yRel, vx_ms=tr.vLead, vy_ms=tr.vLat))
  return out


@dataclass
class RoundaboutMonitor:
  """Feed it the distance to the edge of the nearest mapped roundabout, `inf` when none is near."""
  phase: Phase = Phase.NONE
  _nearest: float = float("inf")
  _track: deque[tuple[float, float]] = field(default_factory=deque)  # (odometer, distance)
  _odometer: float = 0.0
  _last_t: float | None = None
  _conflict_t: float = -math.inf

  def reset(self) -> None:
    self.phase = Phase.NONE
    self._nearest = float("inf")
    self._track.clear()
    self._conflict_t = -math.inf

  def _heading_there(self, distance_m: float) -> bool | None:
    """None until the car has driven far enough to tell."""
    self._track.append((self._odometer, distance_m))
    while len(self._track) > 2 and self._odometer - self._track[1][0] >= HEADING_WINDOW_M:
      self._track.popleft()
    driven = self._odometer - self._track[0][0]
    if driven < HEADING_WINDOW_M:
      return None
    return (self._track[0][1] - distance_m) / driven >= MIN_CLOSING_RATIO

  def update(self, t: float, v_ego: float, distance_m: float, actors: Iterable[RoundaboutActor] = (),
             posted_kph: float = 0.0) -> RoundaboutAdvice:
    v = max(0.0, v_ego)
    if self._last_t is not None:
      self._odometer += v * min(1.0, max(0.0, t - self._last_t))
    self._last_t = t
    if not math.isfinite(distance_m):
      self.reset()
      return RoundaboutAdvice()

    self._nearest = min(self._nearest, distance_m)
    heading = self._heading_there(distance_m)
    if self.phase == Phase.LEAVING:
      if not heading:
        return RoundaboutAdvice(Phase.LEAVING)
      # Closing in again: the next roundabout is so near that the distance never became inf in between.
      self.phase, self._nearest = Phase.NONE, distance_m
    if distance_m > self._nearest + LEAVING_M:
      self.phase = Phase.LEAVING
      return RoundaboutAdvice(Phase.LEAVING)

    if self.phase in (Phase.NONE, Phase.APPROACH) and (v > MAX_APPROACH_MS or posted_kph > MAX_POSTED_KPH or heading is False):
      self.phase = Phase.NONE
      return RoundaboutAdvice()
    if self.phase == Phase.NONE:
      if heading is None:
        return RoundaboutAdvice()
      self.phase = Phase.APPROACH
    if distance_m <= 0.0:
      self.phase = Phase.INSIDE
    if self.phase == Phase.INSIDE:
      return RoundaboutAdvice(Phase.INSIDE, a_max=self._approach(v, 0.0), advisory="Roundabout: signal right to leave")

    if distance_m <= YIELD_ZONE_M:
      if evaluate_roundabout_yield(distance_m, v, actors).should_yield:
        self._conflict_t = t
      if t - self._conflict_t < CLEAR_HOLD_S:
        self.phase = Phase.YIELD
        room = distance_m - STOP_SHORT_M
        a = -YIELD_DECEL_MAX if room <= 0.5 else -min(YIELD_DECEL_MAX, v * v / (2.0 * room))
        return RoundaboutAdvice(Phase.YIELD, a_max=min(a, self._approach(v, distance_m)), should_stop=v < 0.4,
                                advisory="Roundabout: yield to traffic from the left")
    self.phase = Phase.APPROACH
    return RoundaboutAdvice(Phase.APPROACH, a_max=self._approach(v, distance_m), advisory="Roundabout: give way to the left")

  @staticmethod
  def _approach(v: float, distance_m: float) -> float:
    """Follow a constant-deceleration profile down to entry speed."""
    target = math.sqrt(ENTRY_SPEED_MS ** 2 + 2.0 * APPROACH_DECEL * max(distance_m - STOP_SHORT_M, 0.0))
    if v < target - 1.0:
      return float("inf")
    return max(-APPROACH_DECEL_MAX, min(1.0, (0.0 if distance_m <= STOP_SHORT_M else -APPROACH_DECEL * v / target) + 0.5 * (target - v)))
