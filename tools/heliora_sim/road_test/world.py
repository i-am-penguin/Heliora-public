"""Road users, what triggers them, and the situations they make up."""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import NamedTuple

from tools.heliora_sim.physics import MODEL_Y_LENGTH_M, MODEL_Y_WIDTH_M, Road, make_straight_road

KPH = 1.0 / 3.6
LANE_M = 3.65


# When something happens. Distances are bumper to bumper from the ego to the road user.
class At(NamedTuple):
  t: float


class Gap(NamedTuple):
  m: float


class Tta(NamedTuple):
  """Seconds until the ego would reach the road user at its present speed."""
  s: float


class Then(NamedTuple):
  """Seconds after the previous step of this road user."""
  s: float


# What happens
class Speed(NamedTuple):
  v: float
  accel: float


class Shift(NamedTuple):
  """Smooth sideways move to lateral position d."""
  d: float
  duration: float


class Cross(NamedTuple):
  """Walk or drive sideways at a constant speed until lateral position d."""
  d: float
  speed: float


Trigger = At | Gap | Tta | Then
Action = Speed | Shift | Cross

DIMENSIONS = {  # length, width in the direction of the road
  "car": (4.6, 1.9),
  "van": (5.9, 2.0),
  "truck": (16.5, 2.5),
  "bus": (12.0, 2.5),
  "motorcycle": (2.2, 0.8),
  "bicycle": (1.8, 0.6),
  "pedestrian": (0.6, 0.6),
  "animal": (2.4, 1.0),
  "debris": (1.0, 1.0),
  "cone": (0.4, 0.4),
}
VEHICLES = ("car", "van", "truck", "bus", "motorcycle")
TALL = ("truck", "bus")


@dataclass
class Actor:
  name: str
  gap0: float  # bumper to bumper, negative when it starts behind the ego
  v: float  # along the road, negative when it comes towards the ego
  d: float = 0.0
  steps: list[tuple[Trigger, Action]] = field(default_factory=list)
  kind: str = "car"
  length: float = 0.0
  width: float = 0.0
  sight_m: float = math.inf  # hidden by a crest, a wall or parked cars until this close
  follows_ego: bool = False  # a driver behind who reacts to the ego
  hazard: bool = True  # False when its moves call for no reaction from the ego

  # state
  s: float = 0.0
  a: float = 0.0
  vd: float = 0.0
  d0: float = 0.0

  def __post_init__(self) -> None:
    length, width = DIMENSIONS[self.kind]
    self.length = self.length or length
    self.width = self.width or width
    half = (MODEL_Y_LENGTH_M + self.length) / 2.0
    self.s = self.gap0 + half if self.gap0 >= 0.0 else self.gap0 - half
    self.d0 = self.d
    self._next = 0
    self._last_t = 0.0
    self._speed: Speed | None = None
    self._side: tuple[Action, float, float] | None = None
    self.first_move_t: float | None = None
    self._ego_seen: list[tuple[float, float]] = []

  def gap(self, ego_s: float) -> float:
    return self.s - ego_s - (MODEL_Y_LENGTH_M + self.length) / 2.0

  def _due(self, trigger: Trigger, t: float, ego_s: float, ego_v: float) -> bool:
    gap = self.gap(ego_s)
    if isinstance(trigger, At):
      return t >= trigger.t
    if isinstance(trigger, Gap):
      return gap <= trigger.m
    if isinstance(trigger, Tta):
      return gap <= trigger.s * max(0.1, ego_v - self.v)
    return t >= self._last_t + trigger.s

  def step(self, t: float, dt: float, ego_s: float, ego_d: float, ego_v: float) -> None:
    while self._next < len(self.steps) and self._due(self.steps[self._next][0], t, ego_s, ego_v):
      action = self.steps[self._next][1]
      self._next += 1
      self._last_t = t
      if self.first_move_t is None:
        self.first_move_t = t
      if isinstance(action, Speed):
        self._speed = action
      else:
        self._side = (action, t, self.d)

    if self.follows_ego:
      self._follow(ego_s, ego_d, ego_v, dt)
    elif self._speed is not None:
      dv = self._speed.v - self.v
      step = math.copysign(min(abs(dv), abs(self._speed.accel) * dt), dv)
      self.a = step / dt
      self.v += step
    self.s += self.v * dt

    prev_d = self.d
    if self._side is not None:
      action, t0, d_from = self._side
      if isinstance(action, Shift):
        u = min(1.0, (t - t0) / max(action.duration, dt))
        self.d = d_from + (action.d - d_from) * (10 * u ** 3 - 15 * u ** 4 + 6 * u ** 5)
      else:
        left = action.d - self.d
        self.d += math.copysign(min(abs(left), action.speed * dt), left)
    self.vd = (self.d - prev_d) / dt

  def _follow(self, ego_s: float, ego_d: float, ego_v: float, dt: float) -> None:
    """A driver behind: reacts to the ego one second late and brakes at up to 6 m/s^2."""
    gap = ego_s - self.s - (MODEL_Y_LENGTH_M + self.length) / 2.0
    self._ego_seen.append((gap, ego_v))
    seen = max(0, len(self._ego_seen) - 1 - round(1.0 / dt))
    then_gap, then_v = self._ego_seen[seen]
    slowing = max(0.0, (self._ego_seen[max(0, seen - round(0.3 / dt))][1] - then_v) / 0.3)
    # the driver expects the ego to have kept slowing in the second since, as in Treiber's human driver model
    seen_v = max(0.0, then_v - slowing)
    seen_gap = then_gap + (then_v + seen_v) / 2.0 - self.v
    if abs(ego_d - self.d) > 1.9 or gap < -1.0:
      self.a = 0.0
      return
    want = max(self.v0_follow, 1.0)
    self.a = idm(self.v, seen_v, max(0.5, seen_gap), want, headway=1.0)
    closing = max(0.0, self.v - seen_v)
    need = closing ** 2 / (2.0 * max(0.5, seen_gap - 1.0))
    if need > 2.5:
      self.a = -need * 1.2
    self.a = max(self.a, -6.0)
    self.v = max(0.0, self.v + self.a * dt)

  # the names that physics.compute_traffic_signals reads
  @property
  def length_m(self) -> float:
    return self.length

  @property
  def width_m(self) -> float:
    return self.width

  @property
  def v0_follow(self) -> float:
    if not hasattr(self, "_v0"):
      self._v0 = self.v
    return self._v0


def idm(v: float, v_lead: float, gap: float, v_want: float, headway: float = 1.5, a_max: float = 1.4, b: float = 2.0, s0: float = 3.0) -> float:
  want_gap = s0 + max(0.0, v * headway + v * (v - v_lead) / (2.0 * math.sqrt(a_max * b)))
  return a_max * (1.0 - (v / max(v_want, 0.1)) ** 4 - (want_gap / max(gap, 0.3)) ** 2)


# What the camera gets wrong, from t0 for the given time
@dataclass(frozen=True)
class Fault:
  kind: str  # dropout, flicker, ghost, frozen, range_scale, speed_bias, lead_accel (what the model predicts instead)
  t0: float
  duration: float
  value: float = 0.0


@dataclass
class Scenario:
  situation: str  # what happens, shared by its variants
  variant: str
  family: str
  about: str
  v_kph: float
  actors: list[Actor] = field(default_factory=list)
  road: Road = field(default_factory=lambda: make_straight_road(6000.0))
  duration: float = 20.0
  set_kph: float = 0.0  # cruise speed, the start speed when 0
  weather: str = "day"  # day, night, haze
  friction: float = 1.0
  grade: float = 0.0  # positive uphill
  wind: float = 0.0  # sideways push in m/s^2
  faults: tuple[Fault, ...] = ()
  bumps: tuple[float, ...] = ()  # distance along the road of unmarked speed bumps
  no_brake: bool = False  # nothing here calls for braking harder than 1.5 m/s^2
  mild: bool = False  # a car that did nothing would hit nobody: scored for comfort and distance
  must_go: bool = False  # the road clears, so the car has to move off again
  seed: int = 0  # another run of the same camera noise

  @property
  def name(self) -> str:
    return f"{self.situation}__{self.variant}"


def overlap_m(d_ego: float, d_other: float, width: float) -> float:
  """Sideways overlap of the two bodies, negative when they are apart."""
  return (MODEL_Y_WIDTH_M + width) / 2.0 - abs(d_other - d_ego)
