"""Brake for people, cyclists and vehicles that are crossing our path, before they are in it.

Works from helioraObjectTracks, so it only acts while the object detector option is on. Each track's movement across our
path is measured, and it counts when it will be in our way around the time that we get there.

The detector sees each camera about five times a second, repeats tracks in between, and works out distance from where the
object meets the road. Its own speeds are the difference between two such looks, so they are mostly noise. Speeds here
come from a line through the last second of looks, and count for as much as the scatter allows.
"""
import math
from collections import deque
from dataclasses import dataclass, field

import numpy as np

from openpilot.common.realtime import DT_MDL
from openpilot.selfdrive.controls.lib.lead_check import Lead
from openpilot.selfdrive.controls.radard import RADAR_TO_CAMERA

MIN_PROB = 0.55  # same as the longitudinal safety overlay
IN_WAY_M = 1.6  # m from our path to the middle of a person: half the car and a bit of room
BEFORE_T = 1.0  # s, still in the way if they leave our path this long before we arrive
AFTER_T = 1.5  # s, or step into it this long after
MIN_LAT_V = {"pedestrian": 0.5, "cyclist": 1.0, "vehicle": 2.0}  # m/s: slower is waiting, riding along or changing lanes
MAX_RANGE_T = 6.0  # s
HISTORY_T = 1.0  # s
MAX_GONE_T = 0.6  # s
MIN_LOOKS = 2  # one may be a false detection
SIDE_NOISE_M = 0.13  # m, of one look
SIDE_NOISE_RATIO = 0.02  # of the distance to the side, because an error in range moves it too
MAYBE_SIGMAS = 2.0  # sure enough of the movement to ease off
SURE_SIGMAS = 2.5  # sure enough to brake as hard as it takes


@dataclass
class _Crosser:
  looks: deque = field(default_factory=deque)  # time, position along the road, position left of our path
  raw: tuple[float, float] = (0.0, 0.0)

  def speeds(self) -> tuple[float, float, float]:
    """Along the road, across it, and the standard error of the latter."""
    t, x, y = np.array(self.looks).T
    if len(t) < 3 or t[-1] - t[0] < 0.3:
      return 0.0, 0.0, math.inf
    noise = SIDE_NOISE_M + SIDE_NOISE_RATIO * float(np.mean(np.abs(y)))
    t = t - t.mean()
    return float(t @ x / (t @ t)), float(t @ y / (t @ t)), noise / math.sqrt(t @ t)


def _in_way(y: float, vy: float, t_arrive: float) -> bool:
  if vy == 0.0:
    return abs(y) < IN_WAY_M
  enter, leave = sorted(((-IN_WAY_M - y) / vy, (IN_WAY_M - y) / vy))
  return leave > max(0.0, t_arrive - BEFORE_T) and enter < t_arrive + AFTER_T


class CrossingUsers:
  def __init__(self, dt=DT_MDL):
    self.dt = dt
    self.reset()

  def reset(self):
    self.seen: dict[tuple[int, str], _Crosser] = {}
    self.maybe: list[Lead] = []  # who seems to start crossing, but it may still be noise
    self.t = 0.0
    self.travelled = 0.0

  def update(self, object_tracks, v_ego: float, path_x, path_y) -> list[Lead]:
    """Everyone who will be in our way, as leads."""
    self.t += self.dt
    self.travelled += v_ego * self.dt
    for tr in object_tracks.tracks if object_tracks is not None and object_tracks.available else []:
      cls = str(getattr(tr, "class"))
      if tr.prob < MIN_PROB or tr.occluded or tr.dRel <= 0.4 or cls not in MIN_LAT_V:
        continue
      c = self.seen.setdefault((tr.trackId, cls), _Crosser())
      raw = (tr.dRel, tr.yRel)
      if raw == c.raw:
        continue  # it was the other camera's turn, or the track is no longer seen
      c.raw = raw
      # yRel is positive to the left, the model's path to the right
      y = tr.yRel + (float(np.interp(tr.dRel, path_x, path_y)) if len(path_x) and len(path_x) == len(path_y) else 0.0)
      c.looks.append((self.t, self.travelled + tr.dRel - RADAR_TO_CAMERA, y))

    out: list[Lead] = []
    self.maybe = []
    for key, c in list(self.seen.items()):
      while c.looks and self.t - c.looks[0][0] > HISTORY_T:
        c.looks.popleft()
      if not c.looks or self.t - c.looks[-1][0] > MAX_GONE_T:
        del self.seen[key]
      elif len(c.looks) >= MIN_LOOKS:
        self._judge(key[1], c, v_ego, out)
    return out

  def _judge(self, cls: str, c: _Crosser, v_ego: float, out: list[Lead]) -> None:
    vx, vy, error = c.speeds()
    if cls != "pedestrian" and (abs(vy) < vx or abs(vy) < MIN_LAT_V[cls]):
      return  # moves along the road, so the driving model has it as a lead
    if abs(vy) < max(MIN_LAT_V[cls], MAYBE_SIGMAS * error):
      vy = 0.0
    recent = np.array(c.looks)[-3:]
    age = self.t - recent[:, 0]
    d = float(np.mean(recent[:, 1])) - self.travelled
    y = float(np.mean(recent[:, 2] + vy * age))
    t_arrive = max(d, 0.0) / max(v_ego, 1.0)
    if d <= -1.0 or t_arrive > MAX_RANGE_T or not _in_way(y, vy, t_arrive):
      return
    sure = abs(y) < IN_WAY_M or abs(vy) > SURE_SIGMAS * error
    (out if sure else self.maybe).append(Lead(max(d, 0.0), 0.0, 0.0))
