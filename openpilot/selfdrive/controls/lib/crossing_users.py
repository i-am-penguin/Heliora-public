"""Brake for people, animals, cyclists and vehicles that are crossing our path, before they are in it.

Works from helioraObjectTracks, so it only acts while the object detector option is on. Each track's movement across our
path is measured, and it counts when it will be in our way around the time that we get there.

The detector looks in three directions in turn, up to ten times a second in all, and follows everybody in each of them
separately. Somebody who is in two of them is put together again here. It repeats tracks in between, and works out distance
from where the object meets the road. Its own speeds are the difference between two such looks, so they are mostly noise.
Speeds here come from a line through the last 1.5 s of looks, and count for as much as the scatter allows.
"""
import math
from collections import deque
from dataclasses import dataclass, field
from types import SimpleNamespace

import numpy as np

from openpilot.common.realtime import DT_MDL
from openpilot.selfdrive.controls.lib.heliora_longitudinal_safety import VEHICLE_IN_WAY_M
from openpilot.selfdrive.controls.lib.lead_check import Lead
from openpilot.selfdrive.controls.radard import RADAR_TO_CAMERA

MIN_PROB = 0.55  # same as the longitudinal safety overlay
IN_WAY_M = 1.6  # m from our path to the middle of a person: half the car and a bit of room
ANIMAL_IN_WAY_M = 2.3  # up to 3 m long
BEFORE_T = 1.0  # s, still in the way if they leave our path this long before we arrive
AFTER_T = 1.5  # s, or step into it this long after
MIN_LAT_V = {"cyclist": 1.0, "vehicle": 2.0}  # m/s: slower is waiting, riding along or changing lanes
CLASSES = ("pedestrian", "animal", *MIN_LAT_V)
MAX_RANGE_T = 6.0  # s
HISTORY_T = 1.5  # s
MAX_GONE_T = 0.6  # s
MIN_LOOKS = 2  # one may be a false detection
MAYBE_LOOKS = 3  # the first two don't tell which way they walk, which is not enough to slow down for somebody who may just stand there
SAME_SIGMAS = 2.0  # two tracks this close together, in terms of their error, are one person seen in two views
SAME_SIDE_M = 1.5  # but never further apart than this to the side, or it is somebody who walks next to them
# Expected noise of one look. The real noise is measured while driving, and may be higher.
SIDE_NOISE_M = 0.1  # m, when the detector doesn't say how sure it is
SIDE_NOISE_RATIO = 0.015  # of the distance to the side, because an error in range moves it too
FRESH_NOISE = 0.6  # of the error: the rest stays the same from look to look, so it doesn't look like movement
SURE_IN_WAY = 0.6  # chance that they really are in the way, to brake as hard as it takes
MAYBE_IN_WAY = 0.12  # to ease off, more the surer it gets
FAR_SIDE_M = 6.5  # m from our path, when far ahead: uninformative noise must not trigger braking
FAR_DIST_M = 45.0  # m
FAR_MAYBE_IN_WAY = 0.25
EASE_OFF_V = [0.5, 3.0]  # m/s^2, from maybe to sure
WALKS = ((0.0, 0.7), (0.8, 0.05), (1.4, 0.05), (2.2, 0.05), (-0.8, 0.05), (-1.4, 0.05), (-2.2, 0.05))  # m/s across our path, and how common
APPEARS_T = 2.5  # s: somebody first seen this close was hidden, so they are probably walking into the road rather than waiting
APPEARS_MAX_D = 50.0  # m: further away than this on a highway is normal range entry, not stepping out from cover
APPEARS_MAX_SIDE_M = 5.5  # m: far beside the road is not stepping out from roadside cover
APPEARS_WAITING = 0.2  # how much less common it then is that they stand still or walk away
SPEED_SIGMAS = 1.5  # a vehicle counts as this much faster than measured
NOISE_PRIOR_LOOKS = 10  # how many looks the expected noise is worth
NOISE_MEMORY = 0.98  # per look
MAYBE_SIGMAS = 2.6  # sure enough of the movement to ease off
SURE_SIGMAS = 3.3  # sure enough to brake as hard as it takes


@dataclass
class _Crosser:
  cls: str
  looks: deque = field(default_factory=deque)  # time, position along the road, position left of our path, expected error of both positions
  raw: dict[int, tuple[float, float]] = field(default_factory=dict)  # the last position of each track that this person has
  appeared: bool = False  # close by, from behind something

  def fit(self) -> tuple[np.ndarray, np.ndarray, float, float] | None:
    """The line through all looks: its middle and slope in time, along the road and across it. Then the expected noise of
    one look across the road, and of the slope."""
    looks = np.array(self.looks)
    if len(looks) < 3 or looks[-1, 0] - looks[0, 0] < 0.25:
      return None
    middle = looks.mean(axis=0)
    t = looks[:, 0] - middle[0]
    noise = SIDE_NOISE_M + SIDE_NOISE_RATIO * abs(float(middle[2])) + FRESH_NOISE * float(middle[4])
    return middle, t @ (looks - middle) / (t @ t), noise, noise / math.sqrt(t @ t)


def _chance_in_way(y: float, reach: float, error: float) -> float:
  """That somebody measured at y is within reach of our path."""
  return _below(reach - y, error) - _below(-reach - y, error)


def _below(x: float, error: float) -> float:
  """Chance that a measurement with this error is off by less than x."""
  return 0.5 * (1.0 + math.erf(x / (max(error, 1e-3) * math.sqrt(2.0))))


def _chance_will_be_in_way(y: float, vy: float, age: float, side_error: float, speed_error: float, t_arrive: float, reach: float,
                           appeared: bool = False) -> float:
  """For somebody on foot: weighs standing still against walking either way, by how well the measured movement fits each."""
  total = in_way = 0.0
  for v, prior in WALKS:
    weight = prior * (math.exp(-0.5 * ((vy - v) / speed_error) ** 2) if math.isfinite(speed_error) else 1.0) + 1e-9
    if appeared and v * y >= 0.0:
      weight *= APPEARS_WAITING
    # Where they have to be now to be in the way when we get there
    toward, away = v * (age + max(0.0, t_arrive - BEFORE_T)), v * (age + t_arrive + AFTER_T)
    lo, hi = -reach - max(toward, away), reach - min(toward, away)
    total += weight
    in_way += weight * max(0.0, _below(hi - y, side_error) - _below(lo - y, side_error))
  return in_way / total


def _in_way(y: float, vy: float, t_arrive: float, reach: float) -> bool:
  if vy == 0.0:
    return abs(y) < reach
  enter, leave = sorted(((-reach - y) / vy, (reach - y) / vy))
  return leave > max(0.0, t_arrive - BEFORE_T) and enter < t_arrive + AFTER_T


class CrossingUsers:
  def __init__(self, dt=DT_MDL):
    self.dt = dt
    self.misses = self.looks = 0.0  # how far looks fall from where they are expected: squares, in terms of the expected noise
    self.reset()

  def reset(self):
    self.seen: dict[int, _Crosser] = {}
    self.owner: dict[tuple[int, str], int] = {}  # whose track it is, in seen
    # Who seems to be in the way or to start crossing, but it may still be noise, and the hardest braking for it in m/s^2
    self.maybe: list[tuple[Lead, float]] = []
    self.users: list[SimpleNamespace] = []  # everybody who was seen often enough, averaged, as tracks relative to our path
    self.t = 0.0
    self.travelled = 0.0
    self.people = 0
    self.v_ego = 0.0

  def _measure_noise(self, c: _Crosser, y: float) -> None:
    if (fit := c.fit()) is None:
      return
    middle, slope, noise, error = fit
    ahead = self.t - middle[0]
    spread = noise ** 2 * (1.0 + 1.0 / len(c.looks)) + (error * ahead) ** 2
    miss = float(y - middle[2] - slope[2] * ahead) ** 2 / spread
    self.misses = NOISE_MEMORY * self.misses + min(miss, 16.0)  # a bigger miss is somebody who turns
    self.looks = NOISE_MEMORY * self.looks + 1.0

  @property
  def noise_scale(self) -> float:
    return max(1.0, math.sqrt((NOISE_PRIOR_LOOKS + self.misses) / (NOISE_PRIOR_LOOKS + self.looks)))

  def update(self, object_tracks, v_ego: float, path_x, path_y) -> list[Lead]:
    """Everyone who will be in our way, as leads."""
    self.t += self.dt
    self.v_ego = v_ego
    self.travelled += v_ego * self.dt
    fresh = []
    for tr in object_tracks.tracks if object_tracks is not None and object_tracks.available else []:
      cls = str(getattr(tr, "class"))
      if tr.prob < MIN_PROB or tr.occluded or tr.dRel <= 0.4 or cls not in CLASSES:
        continue
      key, raw = (tr.trackId, cls), (tr.dRel, tr.yRel)
      if key in self.owner and self.seen[self.owner[key]].raw.get(tr.trackId) == raw:
        continue  # it was another view's turn, or the track is no longer seen
      # yRel is positive to the left, the model's path to the right
      y = tr.yRel + (float(np.interp(tr.dRel, path_x, path_y)) if len(path_x) and len(path_x) == len(path_y) else 0.0)
      fresh.append((key, raw, (self.t, self.travelled + tr.dRel - RADAR_TO_CAMERA, y, tr.dRelStd, tr.yRelStd)))

    self._find_owners(fresh)
    for key, raw, look in fresh:
      c = self.seen[self.owner[key]]
      c.raw[key[0]] = raw
      self._measure_noise(c, look[2])
      c.looks.append(look)

    out: list[Lead] = []
    self.maybe = []
    self.users = []
    for key, c in list(self.seen.items()):
      while c.looks and self.t - c.looks[0][0] > HISTORY_T:
        c.looks.popleft()
      if not c.looks or self.t - c.looks[-1][0] > MAX_GONE_T:
        del self.seen[key]
      elif len(c.looks) >= MIN_LOOKS:
        self._judge(c.cls, c, v_ego, out)
    self.owner = {track: key for track, key in self.owner.items() if key in self.seen}
    return out

  def _find_owners(self, fresh: list) -> None:
    """Give each new track to the person that another view already sees there, or else to somebody new. One look sees everybody once."""
    taken = {self.owner[key] for key, _, _ in fresh if key in self.owner}
    pairs = []
    for key, _, look in fresh:
      if key not in self.owner:
        pairs += [(apart, key, n) for n, c in self.seen.items() if c.cls == key[1] and n not in taken and (apart := self._apart(c, look)) < 1.0]
    for _, key, n in sorted(pairs):
      if key not in self.owner and n not in taken:
        self.owner[key] = n
        taken.add(n)
    for key, raw, look in fresh:
      if key not in self.owner:
        self.people += 1
        self.owner[key] = self.people
        appeared = raw[0] < min(APPEARS_T * self.v_ego, APPEARS_MAX_D) and abs(look[2]) < APPEARS_MAX_SIDE_M
        self.seen[self.people] = _Crosser(cls=key[1], appeared=appeared)

  @staticmethod
  def _apart(c: _Crosser, look: tuple) -> float:
    """How far a look is from where this person was last. Up to 1 it may be the same one."""
    _, x, y, x_std, y_std = c.looks[-1]
    along = abs(look[1] - x) / (1.0 + SAME_SIGMAS * math.hypot(look[3], x_std))
    side = abs(look[2] - y) / min(SAME_SIDE_M, 0.5 + SAME_SIGMAS * math.hypot(look[4], y_std))
    return max(along, side)

  def _judge(self, cls: str, c: _Crosser, v_ego: float, out: list[Lead]) -> None:
    vx, vy, error = 0.0, 0.0, math.inf
    recent = np.array(c.looks)[-3:]
    speed = v_ego  # no claim about the speed of a vehicle until it is measured
    if (fit := c.fit()) is not None:
      _, (_, vx, vy, _, _), noise, error = fit
      speed = min(v_ego, max(0.0, vx) + SPEED_SIGMAS * error / noise * FRESH_NOISE * float(recent[:, 3].mean()))
      error *= self.noise_scale
    side_error = float(recent[:, 4].mean())
    age = self.t - recent[:, 0]
    d = float(np.mean(recent[:, 1])) - self.travelled
    y_mean = float(recent[:, 2].mean())
    t_arrive = max(d, 0.0) / max(v_ego, 1.0)
    add_user = cls == "vehicle" or len(c.looks) >= MAYBE_LOOKS
    if add_user:
      self._add_user(cls, recent, speed, side_error)
    if d <= -1.0 or t_arrive > MAX_RANGE_T:
      return
    if cls in ("pedestrian", "animal"):
      reach = ANIMAL_IN_WAY_M if cls == "animal" else IN_WAY_M
      chance = _chance_will_be_in_way(y_mean, vy, float(age.mean()), side_error, error, t_arrive, reach, c.appeared)
      maybe_thr = FAR_MAYBE_IN_WAY if d > FAR_DIST_M and abs(y_mean) > FAR_SIDE_M else MAYBE_IN_WAY
      if chance > maybe_thr:
        user = Lead(max(d, 0.0), 0.0, 0.0)
        if chance > SURE_IN_WAY:
          out.append(user)
          if not add_user:
            self._add_user(cls, recent, speed, side_error)
        elif len(c.looks) >= MAYBE_LOOKS:
          self.maybe.append((user, float(np.interp(chance, [maybe_thr, SURE_IN_WAY], EASE_OFF_V))))
      return
    if abs(vy) < vx or abs(vy) < MIN_LAT_V[cls]:
      return  # moves along the road, so the driving model has it as a lead
    if abs(vy) < max(MIN_LAT_V[cls], MAYBE_SIGMAS * error):
      vy = 0.0
    y = float(np.mean(recent[:, 2] + vy * age))
    reach = IN_WAY_M
    if not _in_way(y, vy, t_arrive, reach):
      return
    chance = _chance_in_way(y, reach, side_error)
    if chance > SURE_IN_WAY or abs(vy) > SURE_SIGMAS * error:
      out.append(Lead(max(d, 0.0), 0.0, 0.0))
    elif chance > MAYBE_IN_WAY or vy != 0.0:
      self.maybe.append((Lead(max(d, 0.0), 0.0, 0.0), EASE_OFF_V[0]))

  def _add_user(self, cls: str, recent: np.ndarray, speed: float, side_error: float) -> None:
    d, y = float(recent[:, 1].mean()) - self.travelled, float(recent[:, 2].mean())
    if cls == "vehicle":
      if _chance_in_way(y, VEHICLE_IN_WAY_M, side_error) < SURE_IN_WAY:
        return
    elif _chance_in_way(y, ANIMAL_IN_WAY_M if cls == "animal" else IN_WAY_M, side_error) < SURE_IN_WAY:
      if cls == "animal":
        return
      y = math.copysign(max(abs(y), IN_WAY_M), y)  # beside our path, as far as we know
      speed = 0.0
    self.users.append(SimpleNamespace(**{"class": cls}, dRel=max(0.5, d + RADAR_TO_CAMERA), yRel=y, vLead=speed, prob=1.0, occluded=False))
