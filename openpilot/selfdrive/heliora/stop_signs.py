"""Stops at the stop signs that the road camera sees and that stand at the car's own road.

The object detector already looks for stop signs. A sign is an octagon of a known size that faces the traffic it is meant for, so
its size in the picture tells how far away it is, and a narrow one belongs to another road. ``StopSignTracker`` follows
every sign as a fixed point on the road and waits until several looks agree. ``StopSignPlanner`` then brakes to a
stop just before the nearest one, and holds the car there until the driver taps the accelerator, because the comma
cannot see far enough to the sides to tell when the way is clear. It can only lower the planner's acceleration.
"""
from __future__ import annotations

import json
import math
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

MAP_PATH = Path(__file__).resolve().parent / "data" / "uae_stop_signs.json"

SIGN_WIDTH_M = 0.75
EDGE_PX = 2.0
MIN_RED = 0.12
SHOULDER = 0.62             # of half the box: inside the border of an octagon, outside a diamond
MAX_CORNERS = 0.58
MAX_CORNERS_FEW = 0.46        # with less than FEW looks
FEW = 5
MIN_ASPECT = 0.7             # width / height. Seen from the side an octagon gets narrow

# Which signs are ours: meters beside the planned path, right is positive
RIGHT_M = (0.8, 7.0)
LEFT_M = (-6.0, -1.5)

MIN_PROB = 0.45
MIN_HITS = 3
CLEAR_PROB = 0.6             # looks this good count for more
CLEAR_CORNERS = 0.46
CLEAR_HITS = 2
CLEAR_SEEN = 0.6
MAPPED_PROB = 0.25           # where the map has a stop sign, less proof is enough
MAPPED_HITS = 2
MAPPED_WITHIN_M = 25.0
MIN_SEEN = 0.3                # of the pictures since the first sighting
MAX_SIDE_SCATTER_M = 1.2
MIN_TRAVEL_M = 3.0
MAX_RANGE_M = 60.0
MIN_RANGE_M = 4.0
RANGE_STD = 0.07             # of the distance, one look
SIZE_STD = 0.12              # how much the size of signs differs
MAX_SCATTER = 0.12           # of the distance, around a sign that stands still
GATE = 0.25
MATCH_SIDE_M = 2.5
FORGET_UNSURE_S = 1.5
FORGET_SURE_M = 25.0         # a confirmed sign that vanishes further away than this was something else
LOST_S = 1.2

MAX_SPEED = 80.0 / 3.6       # faster roads have no stop signs
MAX_DECEL = 3.5              # openpilot's own limit
START_DECEL = 1.2            # brake steadily from where this much is needed
GIVE_UP_DECEL = 6.0          # seen too late: up to here at least pass it slowly
BRAKE_JERK = 2.5
LATE_JERK = 5.0               # when there is little room left
RELEASE_JERK = 3.0
STOP_BEFORE_SIGN_M = 4.0     # from the camera, so the bumper is about 2 m before the sign
MAPPED_SPEED = 25.0 / 3.6    # the map alone only slows the car, because maps and GPS can be wrong
MAPPED_DECEL = 1.0
ALMOST_STOPPED = 4.0
AT_SIGN_M = 5.0              # a stop this close to the stopping point counts
CREEP_ACCEL = 1.0             # from a queue up to the line
PASSED_M = 12.0              # signs this close to one that was handled are the same junction
OVERRIDE_M = 30.0
LIGHT_WITHIN_M = 25.0
MAX_MESSAGE_AGE_S = 0.5


@dataclass(frozen=True)
class SeenSign:
  """One stop sign in one picture. ``distance`` assumes a sign of SIGN_WIDTH_M."""
  distance: float
  right: float  # meters from straight ahead
  aspect: float
  prob: float
  red: float = 1.0      # of its face, see sign_face()
  corners: float = 0.0


def sign_face(image: np.ndarray, box: tuple[float, float, float, float]) -> tuple[float, float]:
  """How red a sign is above and below its text, and how much its corners look like the background behind it.

  The detector also takes roadworks diamonds, speed limits and no entry signs for stop signs. In a diamond or a
  rectangle with a white edge, the places where an octagon is still red look like something else, and a speed limit
  is white inside. ``image`` is BGR. Corners are 0 when they are as red as the face and 1 when they are background.
  """
  x1, y1, x2, y2 = box
  cx, cy, hw, hh = (x1 + x2) / 2, (y1 + y2) / 2, (x2 - x1) / 2, (y2 - y1) / 2
  reach = max(1, round(0.1 * min(hw, hh)))

  def look(points) -> np.ndarray:
    out = []
    for u, v in points:
      x = int(np.clip(cx + u * hw, 0, image.shape[1] - 1))
      y = int(np.clip(cy + v * hh, 0, image.shape[0] - 1))
      out.append(image[max(0, y - reach):y + reach + 1, max(0, x - reach):x + reach + 1].reshape(-1, 3).mean(0))
    return np.array(out, dtype=float)

  def color(bgr: np.ndarray) -> np.ndarray:
    return np.concatenate([0.3 * bgr, bgr[..., 2:3] - bgr[..., 1:2], bgr[..., 2:3] - bgr[..., 0:1]], axis=-1)

  quarters = ((-1, -1), (1, -1), (-1, 1), (1, 1))
  face = look([(u, v) for u in (-0.3, 0.0, 0.3) for v in (-0.61, 0.61)])
  shoulders = color(look([(SHOULDER * u, SHOULDER * v) for u, v in quarters]))
  to_background = color(look(quarters)) - color(face).mean(0)
  corners = ((shoulders - color(face).mean(0)) * to_background).sum(1) / np.maximum((to_background ** 2).sum(1), 30.0)
  red = (face[:, 2] - face[:, 1]) / (face.sum(1) + 10.0) * 3.0
  return float(np.median(red)), float(np.median(corners))


def locate_signs(camera, cut, detections) -> list[SeenSign]:
  """Turn boxes in a view of the detector into road positions. ``camera`` is a RoadCamera and ``cut`` a Cut."""
  signs = []
  for det in detections:
    x1, y1, x2, y2 = det.box
    if x1 < EDGE_PX or x2 > cut.image.shape[1] - EDGE_PX:
      continue  # partly out of the picture, so its size is unknown
    left, top, right, bottom = cut.to_frame(det.box)
    ahead, side = camera.direction((left + right) / 2, (top + bottom) / 2)
    # The top or the bottom may be cut off or hidden, and a turned sign gets narrow, but the larger side stays right.
    distance = SIGN_WIDTH_M * camera.config.focal_length / max(right - left, bottom - top) * ahead
    values = (distance, side / ahead * distance, (x2 - x1) / max(y2 - y1, 1e-3), det.prob, *sign_face(cut.image, det.box))
    signs.append(SeenSign(*(float(v) for v in values)))  # messages take no numpy numbers
  return signs


@dataclass
class Track:
  position: float  # on the odometer
  right: float     # from the planned path
  scale: float = 1.0
  lost_for: float = 0.0
  confirmed: bool = False
  looks: int = 0           # pictures since it was first seen
  sightings: deque = field(default_factory=lambda: deque(maxlen=40))  # odometer, distance, right of path, aspect, prob, red, corners

  def fit(self) -> None:
    """The sign's position and size from how fast it grew in the picture."""
    s, d = np.array([(x[0], x[1]) for x in self.sightings]).T
    w = 1.0 / (RANGE_STD * d) ** 2
    # position - scale * d = s, and scale is about 1
    a = np.array([[w.sum(), -(w * d).sum()], [-(w * d).sum(), (w * d * d).sum() + 1.0 / SIZE_STD ** 2]])
    b = np.array([(w * s).sum(), -(w * d * s).sum() + 1.0 / SIZE_STD ** 2])
    self.position, self.scale = (float(v) for v in np.linalg.solve(a, b))
    near = sorted(self.sightings, key=lambda x: x[1])[:5]
    self.right = float(np.median([x[2] for x in near])) * self.scale

  @property
  def stands(self) -> bool:
    """Something that moves along with us does not come closer as fast as we drive, and noise jumps around."""
    s, d = np.array([(x[0], x[1]) for x in self.sightings]).T
    if np.sqrt(np.mean(((self.position - s) / (self.scale * d) - 1.0) ** 2)) > MAX_SCATTER:
      return False
    first, last = self.sightings[0], self.sightings[-1]
    travelled = last[0] - first[0]
    return first[1] - last[1] > (0.2 if travelled < 6.0 else 0.4) * travelled

  @property
  def octagon(self) -> bool:
    good = [x for x in self.sightings if x[4] >= MAPPED_PROB][-9:]
    red, corners = np.median([x[5:7] for x in good], axis=0) if good else (0.0, 1.0)
    return red >= MIN_RED and corners <= (MAX_CORNERS_FEW if len(good) < FEW else MAX_CORNERS)

  @property
  def ours(self) -> bool:
    near = sorted(self.sightings, key=lambda x: x[1])[:5]
    beside = RIGHT_M[0] <= self.right <= RIGHT_M[1] or LEFT_M[0] <= self.right <= LEFT_M[1]
    return beside and float(np.median([x[3] for x in near])) >= MIN_ASPECT

  @property
  def acts(self) -> bool:
    return self.ours and self.octagon and self.stands


class StopSignMap:
  """The stop signs in OpenStreetMap. It has few of them, so a sign that is missing here means nothing."""
  AHEAD_M = 120.0
  ACROSS_M = 12.0
  HEADING_DEG = 40.0

  def __init__(self, path: Path = MAP_PATH) -> None:
    rows = json.loads(path.read_text())["stop_signs"] if path.exists() else []
    self.signs = np.array(rows, dtype=float).reshape(-1, 3)

  def next(self, lat: float, lon: float, heading: float) -> float | None:
    """Meters to the next sign for traffic that heads this way (degrees, clockwise from north)."""
    north = (self.signs[:, 0] - lat) * 111320.0
    east = (self.signs[:, 1] - lon) * 111320.0 * math.cos(math.radians(lat))
    h = math.radians(heading)
    ahead, across = north * math.cos(h) + east * math.sin(h), east * math.cos(h) - north * math.sin(h)
    turned = np.abs((self.signs[:, 2] - heading + 180.0) % 360.0 - 180.0)
    fits = ahead[(ahead > 0.0) & (ahead < self.AHEAD_M) & (np.abs(across) < self.ACROSS_M) & (turned < self.HEADING_DEG)]
    return float(fits.min()) if len(fits) else None


class StopSignTracker:
  def __init__(self) -> None:
    self.odometer = 0.0
    self.reset()

  def reset(self) -> None:
    self.tracks: list[Track] = []
    self.ignore_until = -math.inf
    self.mapped: float | None = None  # on the odometer

  def set_mapped(self, distance: float | None) -> None:
    """How far the map says the next stop sign is, after each new GPS position."""
    if distance is not None:
      self.mapped = self.odometer + distance
    elif self.mapped is not None and self.mapped > self.odometer + 10.0:
      self.mapped = None  # turned off before it

  def update(self, dt: float, v_ego: float, signs: list[SeenSign] | None, age: float = 0.0,
             path: tuple[np.ndarray, np.ndarray] | None = None) -> None:
    """``signs`` is None when no new picture arrived. ``path`` is x and y of the planned path, y right."""
    self.odometer += v_ego * dt
    for tr in self.tracks:
      tr.lost_for += dt
    self.tracks = [tr for tr in self.tracks if not self._gone(tr)]
    if signs is None or age > MAX_MESSAGE_AGE_S:
      return
    taken_at = self.odometer - v_ego * age
    for tr in self.tracks:
      tr.looks += 1
    free = list(self.tracks)
    for sign in sorted(signs, key=lambda x: -x.prob):
      if not MIN_RANGE_M <= sign.distance <= MAX_RANGE_M:
        continue
      right = sign.right - self._path_at(sign.distance, path)
      best = min(free, key=lambda tr: self._mismatch(tr, taken_at, sign.distance, right), default=None)
      if best is None or self._mismatch(best, taken_at, sign.distance, right) > 1.0:
        best = Track(taken_at + sign.distance, right, looks=1)
        self.tracks.append(best)
      else:
        free.remove(best)
      best.sightings.append((taken_at, sign.distance, right, sign.aspect, sign.prob, sign.red, sign.corners))
      best.lost_for = 0.0
      best.fit()
      best.confirmed = best.confirmed or self._sure(best)

  @staticmethod
  def _path_at(distance: float, path: tuple[np.ndarray, np.ndarray] | None) -> float:
    if path is None or len(path[0]) != len(path[1]) or len(path[0]) == 0:
      return 0.0
    return float(np.interp(distance, *path))

  @staticmethod
  def _mismatch(tr: Track, taken_at: float, distance: float, right: float) -> float:
    ahead = max(tr.position - taken_at, 1.0)
    return max(abs(distance * tr.scale - ahead) / (GATE * ahead + 1.5), abs(right * tr.scale - tr.right) / (MATCH_SIDE_M + 0.06 * ahead))

  def _gone(self, tr: Track) -> bool:
    ahead = tr.position - self.odometer
    if ahead < -PASSED_M:
      return True
    if not tr.confirmed:
      return tr.lost_for > FORGET_UNSURE_S
    return tr.lost_for > LOST_S and tr.sightings[-1][1] > FORGET_SURE_M and ahead < 0.8 * tr.sightings[-1][1]

  def _sure(self, tr: Track) -> bool:
    mapped = self.mapped is not None and abs(self.mapped - tr.position) < MAPPED_WITHIN_M
    good = [x for x in tr.sightings if x[4] >= (MAPPED_PROB if mapped else MIN_PROB)]
    clear = [x for x in good if x[4] >= CLEAR_PROB and x[6] <= CLEAR_CORNERS]
    came_closer = clear[0][1] - clear[-1][1] if clear else 0.0
    steady = len(clear) >= max(CLEAR_HITS, CLEAR_SEEN * tr.looks) and abs(came_closer - (clear[-1][0] - clear[0][0])) < MAX_SCATTER * clear[-1][1]
    if len(tr.sightings) < MIN_SEEN * tr.looks:
      return False  # noise comes back in the same place now and then, a sign most of the time
    if np.std([x[2] for x in tr.sightings][-FEW:]) > MAX_SIDE_SCATTER_M:
      return False
    enough = len(good) >= (MAPPED_HITS if mapped else MIN_HITS) or steady
    if not enough or good[-1][0] - good[0][0] < MIN_TRAVEL_M:
      return False
    return tr.acts

  def map_only(self) -> float | None:
    """Meters to a sign that is on the map and that the camera has not confirmed."""
    if self.mapped is None or self.mapped < self.ignore_until or self.mapped < self.odometer:
      return None
    return self.mapped - self.odometer

  def nearest(self) -> Track | None:
    ahead = [tr for tr in self.tracks if tr.confirmed and tr.acts and tr.position > self.ignore_until]
    return min(ahead, key=lambda tr: tr.position, default=None)


class StopSignPlanner:
  """Turns a confirmed sign into an upper limit on acceleration and a stop that lasts until the driver taps the accelerator."""

  def __init__(self, dt: float) -> None:
    self.dt = dt
    self.tracker = StopSignTracker()
    self.accel = math.inf  # inf while no sign limits the car
    self.holding = False
    self.light = False

  def reset(self) -> None:
    """The car is not under openpilot's control. The tracker keeps watching, so that it knows the road at engagement."""
    self.accel = math.inf
    self.holding = False

  @property
  def advisory(self) -> str:
    if self.holding:
      return "Stop sign: tap the accelerator when the way is clear"
    return "Stop sign" if math.isfinite(self.accel) else ""

  def _handled(self, position: float) -> None:
    self.tracker.ignore_until = max(self.tracker.ignore_until, position + PASSED_M)
    self.holding = False

  def update(self, v_ego: float, a_prev: float, signs: list[SeenSign] | None, age: float = 0.0,
             path: tuple[np.ndarray, np.ndarray] | None = None, gas_pressed: bool = False, engaged: bool = True,
             light_m: float = math.inf) -> tuple[float, bool]:
    """Returns the highest acceleration to allow, and whether to stay stopped. ``a_prev`` is the planner's last output.

    ``light_m`` is how far away the stop line of a traffic light is that shows a color.
    """
    tracker = self.tracker
    tracker.update(self.dt, v_ego, signs, age, path)
    target = tracker.nearest()
    remaining = target.position - STOP_BEFORE_SIGN_M - tracker.odometer if target is not None else math.inf

    if gas_pressed and (self.holding or math.isfinite(self.accel)):
      # The driver goes, or has decided that there is nothing to stop for
      self._handled(target.position if target is not None else tracker.odometer)
      tracker.ignore_until = max(tracker.ignore_until, tracker.odometer + OVERRIDE_M)
      self.accel = math.inf
      return self.accel, False
    if not engaged:
      if target is not None and v_ego < 0.5 and remaining < AT_SIGN_M:
        self._handled(target.position)  # the driver has already stopped for it
      self.reset()
      return self.accel, False

    if self.holding:
      return min(self.accel, -0.5), True
    if target is not None and remaining < -AT_SIGN_M and v_ego > ALMOST_STOPPED:
      self._handled(target.position)  # too late
      remaining = math.inf
    # Where a traffic light works, the signs there don't count
    self.light = math.isfinite(light_m) and (not math.isfinite(remaining) or abs(light_m - remaining) < LIGHT_WITHIN_M)
    if self.light:
      remaining = math.inf
    if v_ego < 0.3 and remaining < AT_SIGN_M:
      self.holding = True
      return min(self.accel, -0.5), True
    wanted = self._wanted(v_ego, remaining)
    if wanted is None:
      if math.isfinite(self.accel):
        self.accel += RELEASE_JERK * self.dt
        if self.accel > max(a_prev, 0.0) + 0.5:  # something else limits the car again
          self.accel = math.inf
      return self.accel, False
    start = self.accel if math.isfinite(self.accel) else max(a_prev, -MAX_DECEL)
    jerk = LATE_JERK if wanted < -2.0 else BRAKE_JERK
    self.accel = min(max(wanted, start - jerk * self.dt), start + RELEASE_JERK * self.dt)
    return self.accel, False

  def _wanted(self, v_ego: float, remaining: float) -> float | None:
    if not math.isfinite(remaining):
      return None if self.light else self._slow_for_map(v_ego)
    braking = math.isfinite(self.accel)
    if remaining <= 0.5:
      return -2.0 if v_ego < ALMOST_STOPPED else -MAX_DECEL if braking else None
    needed = v_ego ** 2 / (2.0 * remaining)
    if not braking and (needed < START_DECEL or needed > GIVE_UP_DECEL or v_ego > MAX_SPEED):
      return None
    # Slower than needed, as behind a queue: roll on to the line
    slack = math.sqrt(2.0 * START_DECEL * remaining) - v_ego
    if slack > 0.0:
      return min(CREEP_ACCEL, 0.8 * slack - needed)
    return -min(needed, MAX_DECEL)

  def _slow_for_map(self, v_ego: float) -> float | None:
    distance = self.tracker.map_only()
    if distance is None or v_ego > MAX_SPEED:
      return None
    if v_ego < MAPPED_SPEED + 0.5:
      return max(0.0, 0.5 * (MAPPED_SPEED - v_ego)) if v_ego > MAPPED_SPEED - 1.0 or math.isfinite(self.accel) else None
    needed = (v_ego ** 2 - MAPPED_SPEED ** 2) / (2.0 * max(distance - 10.0, 1.0))
    if needed < 0.6 * MAPPED_DECEL and not math.isfinite(self.accel):
      return None
    return -min(needed, MAPPED_DECEL)
