"""Slows down gently for speed bumps that the camera sees.

A single frame never brakes. ``BumpTracker`` waits until several frames agree on one bump that
stays put on the road while the car drives towards it. ``SpeedBumpPlanner`` then asks for a
gentle slowdown. It can only lower the planner's acceleration, brakes at most SURE_DECEL, and
never slows the car below BUMP_SPEED, so a false bump costs some speed and never a hard stop.
"""
from __future__ import annotations

import math
from collections import deque

import numpy as np

from openpilot.selfdrive.heliora.speed_bump_vision import MIN_RANGE_M, SeenBump

BUMP_SPEED = 20.0 / 3.6     # m/s, comfortable over a bump of unknown height
MAX_ROAD_SPEED = 80.0 / 3.6  # m/s, faster roads have no bumps, so anything seen there is something else
MAX_DECEL = 1.5              # m/s^2, once a bump is confirmed
SURE_DECEL = 2.0             # m/s^2, once twice as many frames agree
START_DECEL = 0.8            # m/s^2, coast on until the bump needs at least this much
BRAKE_JERK = 2.0             # m/s^3
RELEASE_JERK = 1.0           # m/s^3
STOP_SHORT_M = 2.0           # reach BUMP_SPEED this far before the bump
COAST_M = 2.5                # let go of the brakes from here, so the nose is not down when the wheels hit the bump
CAR_BEHIND_CAMERA_M = 4.0    # the rear wheels are off a short bump this far after the camera passes it

MIN_PROB = 0.5
MIN_HITS = 3                 # the camera is looked at 4 times a second, see bumpd.py
MIN_SEEN_S = 0.4
MIN_TRAVEL_M = 3.0
MIN_HIT_RATIO = 0.6
LANE_HALF_M = 0.9            # a bump has to reach across the car's own wheels
LOST_S = 0.8
BLIND_M = 14.0               # closer than this the bonnet may hide the bump, as it does in comma's demo drive
MAX_MESSAGE_AGE_S = 0.5
MAX_FALSE_ALARMS = 2         # after this many confirmed bumps vanished in a row, ignore the camera for a while
FALSE_ALARM_PAUSE_M = 500.0
OVERRIDE_PAUSE_M = 40.0


class BumpTracker:
  """Follows the nearest bump in the car's path as a fixed point on the road."""

  def __init__(self) -> None:
    self.odometer = 0.0
    self.reset()

  def reset(self) -> None:
    self._drop()
    self.false_alarms = 0
    self.pause_until = -math.inf

  def _drop(self) -> None:
    self.position: float | None = None  # on the odometer
    self.confirmed = False
    self.lost_for = 0.0
    self.age = 0.0
    self.frames = 0
    self.sightings: deque[tuple[float, float]] = deque(maxlen=40)  # odometer, measured distance

  @property
  def distance(self) -> float | None:
    """Meters from the camera to a confirmed bump. Negative once the camera has passed it."""
    return self.position - self.odometer if self.confirmed and self.position is not None else None

  def ignore_for(self, meters: float) -> None:
    self._drop()
    self.pause_until = self.odometer + meters

  def update(self, dt: float, v_ego: float, bumps: list[SeenBump] | None, age: float = 0.0,
             path: tuple[np.ndarray, np.ndarray] | None = None) -> None:
    """``bumps`` is None when no new camera result arrived. ``path`` is x and y of the planned path, y right."""
    self.odometer += v_ego * dt
    self.lost_for += dt
    self.age += dt

    if self.position is not None:
      ahead = self.position - self.odometer
      if ahead < -CAR_BEHIND_CAMERA_M:
        if self.confirmed:
          self.false_alarms = 0
        self._drop()
      elif self.lost_for > LOST_S and (self.sightings[-1][1] > BLIND_M or not self.confirmed):
        false_alarm = self.confirmed
        self._drop()
        if false_alarm:
          self.false_alarms += 1
          if self.false_alarms >= MAX_FALSE_ALARMS:
            self.false_alarms = 0
            self.ignore_for(FALSE_ALARM_PAUSE_M)

    if bumps is None or age > MAX_MESSAGE_AGE_S or self.odometer < self.pause_until:
      return
    if v_ego > MAX_ROAD_SPEED and not self.confirmed:
      self._drop()
      return
    self.frames += 1
    taken_at = self.odometer - v_ego * age
    seen = [b.distance for b in bumps if b.prob >= MIN_PROB and b.distance > MIN_RANGE_M and self._in_path(b, path)]
    if not seen:
      return
    if self.position is None:
      self._drop()
      self.position, self.frames = taken_at + min(seen), 1
    else:
      expected = self.position - taken_at
      distance = min(seen, key=lambda d: abs(d - expected))
      # A nodding car moves far bumps by meters, near ones hardly at all.
      if abs(distance - expected) > 1.5 + 0.004 * max(expected, distance) ** 2:
        return
      self.position += 0.3 * (distance - expected)
      seen = [distance]
    self.lost_for = 0.0
    self.sightings.append((taken_at, min(seen)))
    self.confirmed = self.confirmed or self._agree()

  @property
  def sure(self) -> bool:
    return self.confirmed and len(self.sightings) >= 2 * MIN_HITS

  @staticmethod
  def _in_path(bump: SeenBump, path: tuple[np.ndarray, np.ndarray] | None) -> bool:
    center = float(np.interp(bump.distance, *path)) if path is not None and len(path[0]) == len(path[1]) > 0 else 0.0
    return bump.y_left < center - LANE_HALF_M and bump.y_right > center + LANE_HALF_M

  def _agree(self) -> bool:
    travelled, distance = np.array(self.sightings).T
    if len(self.sightings) < MIN_HITS or self.age < MIN_SEEN_S or np.ptp(travelled) < MIN_TRAVEL_M:
      return False
    if len(self.sightings) < MIN_HIT_RATIO * self.frames:
      return False
    # A real bump comes 1 m closer per meter driven. A reflection, or a frozen detection, does not.
    offset = travelled - travelled.mean()
    slope = float(offset @ (distance - distance.mean()) / (offset @ offset))
    return -1.6 < slope < -0.5


class SpeedBumpPlanner:
  """Turns a confirmed bump into an upper limit on acceleration."""

  def __init__(self, dt: float) -> None:
    self.dt = dt
    self.tracker = BumpTracker()
    self.accel = math.inf  # inf while no bump limits the car

  def reset(self) -> None:
    self.tracker.reset()
    self.accel = math.inf

  def update(self, v_ego: float, a_prev: float, bumps: list[SeenBump] | None, age: float = 0.0,
             path: tuple[np.ndarray, np.ndarray] | None = None, gas_pressed: bool = False) -> float:
    """``a_prev`` is the planner's last output, where the slowdown starts from."""
    self.tracker.update(self.dt, v_ego, bumps, age, path)
    if gas_pressed:
      # The driver has decided there is nothing to slow down for.
      self.tracker.ignore_for(OVERRIDE_PAUSE_M)
      self.accel = math.inf
      return self.accel

    wanted = self._wanted(v_ego)
    if wanted is None:
      if math.isfinite(self.accel):
        self.accel += RELEASE_JERK * self.dt
        if self.accel > max(a_prev, 0.0) + 0.5:  # something else limits the car again
          self.accel = math.inf
    else:
      start = self.accel if math.isfinite(self.accel) else max(a_prev, -SURE_DECEL)
      self.accel = min(max(wanted, start - BRAKE_JERK * self.dt), start + RELEASE_JERK * self.dt)
    return self.accel

  def _wanted(self, v_ego: float) -> float | None:
    distance = self.tracker.distance
    if distance is None:
      return None
    if v_ego <= BUMP_SPEED + 0.5:
      return min(0.5, 0.8 * (BUMP_SPEED - v_ego))
    if distance < COAST_M:
      return 0.0
    room = distance - STOP_SHORT_M
    needed = (v_ego ** 2 - BUMP_SPEED ** 2) / (2.0 * room)
    if needed < START_DECEL and not math.isfinite(self.accel):
      return None
    return -min(needed, SURE_DECEL if self.tracker.sure else MAX_DECEL)
