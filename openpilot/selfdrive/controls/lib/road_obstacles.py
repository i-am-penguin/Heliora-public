"""Cones and debris that lie on the road: where they are, how hard to brake for them, and when the car is driving through roadworks.

They come from helioraObjectTracks, so nothing here happens unless the object detector option is on. Single looks are noisy and some
are wrong, so each one is put on a map that moves with the car. Debris counts once it was seen twice in the same place on the
road, which luggage on a truck never is. A cone counts when it was seen twice or has other cones around it. Before that, the
car only eases off for it.

The plan only brakes for what is in our way, and eases off while that is not sure yet. Passing beside it inside the lane is up to
InLanePass, and another lane is only ever offered to the driver.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np

from openpilot.common.realtime import DT_MDL

CLASSES = ("cone", "debris")
MIN_PROB = 0.55  # as for everybody else in helioraObjectTracks
HALF_CAR_M = 0.96
HALF_WIDTH_M = {"cone": 0.2, "debris": 0.5}
ROOM_M = 0.15  # closer than this to our side is in the way
CAMERA_TO_BUMPER_M = 1.52
MIN_LOOKS = 2
MAX_RANGE_M = 80.0
MATCH_SIGMAS = 2.5
MATCH_AHEAD_M, MATCH_SIDE_M = 2.0, 0.6  # smallest distance between two looks at the same thing
ROW_M = 25.0  # other cones within this distance belong to the same row
MOVING_SHARE = 0.5  # debris that moved by more than this part of our own way between the first and the last look
MOVING_SIGMAS = 1.5  # how far we have to drive before we can tell, in errors of one look
STEADY_ERROR = 0.6  # the part of a look's error that more looks don't average out
NEAR_M = 12.0  # closer than this it may be below the picture, so it is kept until it is behind us
LOST_S = 3.0
PASSED_M = -7.0  # behind our rear bumper

STOP_GAP_M = 4.0
START_DECEL = 1.2  # m/s^2: with more room than this there is time to look again
MAX_DECEL = 3.0  # cars behind don't expect a stop for something small
MAYBE_DECEL = 1.2
SURE_IN_WAY = 0.6
MAYBE_IN_WAY = 0.25
WAIT_GAP_M = 8.0
BRAKE_JERK, MAYBE_JERK, RELEASE_JERK = 6.0, 2.5, 1.5  # m/s^3

ZONE_CONES = 3
ZONE_SIDE_M = 6.0
ZONE_BEHIND_M = 50.0
ZONE_SHARE = 0.7  # of the set speed, which is about what temporary signs ask for
ZONE_MIN_V, ZONE_MAX_V = 50.0 / 3.6, 80.0 / 3.6
BESIDE_M = 0.6  # passing with less room than this
PASS_LOOKS = 4  # moving over needs more looks than braking
PASS_SPAN_S = 0.80  # and those looks have to last longer than a shadow or a short false burst
PASS_GAP_S = 1.25  # a longer gap starts the confirmation again. Cone looks can be about 1 s apart
PASS_CLEAR_M = 0.18  # room beside the car: more than this is beside the path, not in it
BESIDE_V = 50.0 / 3.6
CAP_DECEL = -1.0  # m/s^2
ZONE_ACCEL = 0.4  # m/s^2, no hurry between cones, as the next one may make us brake again


@dataclass
class Obstacle:
  cls: str
  s: float  # along the road, from where the map started
  y: float  # from our path, + = left
  weight: float
  y_std: float
  first_s: float  # where it seemed to be in the first look, and how far we had driven
  first_travelled: float
  seen_t: float
  looks: int = 1
  stands: bool = False  # it is clear that this doesn't move
  streak_t: float = 0.0  # when the current run of looks began
  streak_looks: int = 1

  @property
  def half_width(self) -> float:
    return HALF_WIDTH_M[self.cls]

  def chance_in_way(self) -> float:
    reach = HALF_CAR_M + self.half_width + ROOM_M
    scale = max(self.y_std, 0.05) * math.sqrt(2.0)
    return 0.5 * (math.erf((reach - self.y) / scale) + math.erf((reach + self.y) / scale))


def lane_middle(left_line: Any, right_line: Any) -> tuple[Any, np.ndarray]:
  """The middle between two of the driving model's lane lines, as a path."""
  return left_line.x, (np.array(left_line.y) + np.array(right_line.y)) / 2.0


class RoadObstacles:
  def __init__(self, dt: float = DT_MDL):
    self.dt = dt
    self.reset()

  def reset(self) -> None:
    self.t = self.travelled = 0.0
    self.found: list[Obstacle] = []
    self.zone_until = -math.inf  # as far as we had driven
    self._last_look: dict[int, tuple[float, float]] = {}
    self._accel = 0.0

  def update(self, object_tracks: Any, v_ego: float, path_x: Any = (), path_y: Any = ()) -> None:
    """``path_y`` is what to measure the side from: our path, or the middle of the lane, + = right as in modelV2."""
    self.t += self.dt
    self.travelled += v_ego * self.dt
    available = object_tracks is not None and object_tracks.available
    looks = {}
    for tr in object_tracks.tracks if available else []:
      cls = str(getattr(tr, "class"))
      if cls not in CLASSES:
        continue
      raw = (float(tr.dRel), float(tr.yRel))
      looks[tr.trackId] = raw
      if self._last_look.get(tr.trackId) == raw or tr.prob < MIN_PROB or not 0.4 < tr.dRel < MAX_RANGE_M:
        continue  # published again, but not a new look
      late = float(np.clip(object_tracks.frameAgeMs * 1e-3, 0.0, 0.5))
      bend = float(np.interp(tr.dRel, path_x, path_y)) if len(path_x) and len(path_x) == len(path_y) else 0.0
      self._add(cls, self.travelled - v_ego * late + tr.dRel - CAMERA_TO_BUMPER_M, tr.yRel + bend, max(tr.dRelStd, 0.3), max(tr.yRelStd, 0.1))
    if available:
      self._last_look = looks

    self.found = [o for o in self.found if self.ahead(o) > PASSED_M - (ZONE_BEHIND_M if o.cls == "cone" else 0.0)
                  and (self.t - o.seen_t < LOST_S or self.ahead(o) < NEAR_M)]
    if sum(o.cls == "cone" and abs(o.y) < ZONE_SIDE_M for o in self.sure) >= ZONE_CONES:
      self.zone_until = self.travelled + ZONE_BEHIND_M

  def _add(self, cls: str, s: float, y: float, s_std: float, y_std: float) -> None:
    near = [(abs(o.s - s) + 3.0 * abs(o.y - y), i) for i, o in enumerate(self.found)
            if o.cls == cls and abs(o.s - s) < max(MATCH_AHEAD_M, MATCH_SIGMAS * s_std) and abs(o.y - y) < max(MATCH_SIDE_M, MATCH_SIGMAS * y_std)]
    weight = 1.0 / s_std ** 2
    if not near:
      self.found.append(Obstacle(cls, s, y, weight, y_std, s, self.travelled, self.t, stands=cls == "cone",
                                 streak_t=self.t, streak_looks=1))
      return
    o = self.found[min(near)[1]]
    share = weight / (o.weight + weight)
    o.s, o.y, o.weight = o.s + share * (s - o.s), o.y + share * (y - o.y), o.weight + weight
    o.y_std = max(STEADY_ERROR * min(o.y_std, y_std), math.sqrt((1.0 - share) ** 2 * o.y_std ** 2 + share ** 2 * y_std ** 2))
    new_look = o.seen_t < self.t  # two boxes in one look are one look
    if new_look and self.t - o.seen_t > PASS_GAP_S:
      o.streak_t, o.streak_looks = self.t, 1
    elif new_look:
      o.streak_looks += 1
    o.looks += new_look
    o.seen_t = self.t
    driven = self.travelled - o.first_travelled
    o.stands = cls == "cone" or (driven > MOVING_SIGMAS * s_std and abs(s - o.first_s) < MOVING_SHARE * driven)

  def ahead(self, o: Obstacle) -> float:
    """Meters from our bumper."""
    return o.s - self.travelled

  @property
  def sure(self) -> list[Obstacle]:
    return [o for o in self.found if o.stands and self._looks(o) >= MIN_LOOKS]

  def _looks(self, o: Obstacle) -> int:
    row = sum(p is not o and p.cls == "cone" and abs(p.s - o.s) < ROW_M for p in self.found) if o.cls == "cone" else 0
    return o.looks + row

  @property
  def in_way(self) -> list[Obstacle]:
    return [o for o in self.sure if self.ahead(o) > -1.0 and o.chance_in_way() > SURE_IN_WAY]

  @property
  def in_zone(self) -> bool:
    return self.travelled < self.zone_until

  def side_free(self, side: float) -> bool:
    """Whether nothing lies in the lane beside us. side: +1 left, -1 right."""
    return not any(1.0 < side * o.y < 5.5 and self.ahead(o) > PASSED_M for o in self.sure)

  def accel(self, v_ego: float) -> float:
    """The braking that what lies in our way calls for, built up and let go smoothly, or how hard it may speed up
    in roadworks. Infinite when there is nothing.
    To be called once for each update."""
    wanted = min(self._needed(v_ego), 0.0)
    jerk = BRAKE_JERK if wanted < -MAYBE_DECEL else MAYBE_JERK
    self._accel = float(np.clip(wanted, self._accel - jerk * self.dt, self._accel + RELEASE_JERK * self.dt))
    return self._accel if self._accel < 0.0 else ZONE_ACCEL if self.in_zone else math.inf

  def _needed(self, v_ego: float) -> float:
    out = math.inf
    for o in self.found:
      d, chance = self.ahead(o), o.chance_in_way()
      if self._looks(o) < MIN_LOOKS:
        chance = min(chance, SURE_IN_WAY)
      if not o.stands or d < -1.0 or chance < MAYBE_IN_WAY:
        continue
      if v_ego < 1.0:
        if d < WAIT_GAP_M and chance > SURE_IN_WAY:
          out = min(out, -0.6)  # don't drive on into it
        continue
      need = v_ego ** 2 / (2.0 * max(d - STOP_GAP_M, 1.0))
      if need > START_DECEL:
        out = min(out, -min(need, MAX_DECEL if chance > SURE_IN_WAY else MAYBE_DECEL))
    return out

  def speed_cap(self, v_cruise: float) -> float:
    """For roadworks, and for passing close by. Infinite when there is no reason."""
    cap = float(np.clip(ZONE_SHARE * v_cruise, ZONE_MIN_V, ZONE_MAX_V)) if self.in_zone else math.inf
    for o in self.sure:
      if self.ahead(o) > PASSED_M and abs(o.y) - o.half_width - HALF_CAR_M < BESIDE_M:
        cap = min(cap, BESIDE_V)
    return cap

  def _confirmed_to_pass(self, o: Obstacle) -> bool:
    """Lateral movement needs a longer, consistent track than braking, and only for something in the path."""
    if not o.stands or self.ahead(o) <= 0.0 or abs(o.y) >= 3.0:
      return False
    if o.streak_looks < PASS_LOOKS or o.seen_t - o.streak_t < PASS_SPAN_S:
      return False
    if self.t - o.seen_t > PASS_GAP_S:
      return False  # not seen for longer than a normal gap between looks
    clearance = abs(o.y) - o.half_width - HALF_CAR_M
    # Debris is often placed wider than it is by the detector, so a small gap beside the car is not
    # treated as being in the path. A cone is narrower and its side is steadier.
    limit = 0.02 if o.cls == "debris" else PASS_CLEAR_M
    return clearance < limit

  def to_pass(self) -> list[tuple[float, float, float]]:
    """What InLanePass may move over for, nearest first: distance, side (+ = left) and half its width.
    Empty when there is something on both sides, as between two rows of cones.
    Only a confirmed track that is in or intruding on the path is offered. Something beside the path,
    or seen only briefly, can still make the car brake, but it must not move it sideways."""
    near = sorted((self.ahead(o), o.y, o.half_width) for o in self.found if self._confirmed_to_pass(o))
    return near if len({y > 0.0 for _, y, _ in near}) == 1 else []
