"""
Gaps in the lane beside us: whether the car may move over by itself, and how to match the speed of that traffic.

The comma's cameras look ahead, so cars ahead in that lane come from the object detector. Nothing measures the cars behind.
All that is known about them is Tesla's blind spot warning, twice a second. A side counts as clear only while that warning
arrives and says so. Missing, stopped, frozen or "not available" means that nobody knows.

None of this stops the driver, who can still start a change with a nudge, as in any openpilot car without blind spot
warnings. It only decides when the indicator alone is enough.

idm_accel and the limit on braking are the IDM and MOBIL rules of HighwayEnv's IDMVehicle (highway_env/vehicle/behavior.py):
MIT License, Copyright (c) 2018 Edouard Leurent, Copyright (c) 2023 Farama Foundation. MOBIL also asks how hard the next car
behind would have to brake. It can't be seen here, so MAX_SLOWER_MS stands in for that.
"""
from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np

from openpilot.selfdrive.controls.radard import RADAR_TO_CAMERA

KPH = 1.0 / 3.6

# HighwayEnv's IDM, with gentler acceleration and bumper to bumper distances
ACC_MAX = 1.5
ACC_MIN = -3.0
DISTANCE_WANTED = 4.0
TIME_WANTED = 1.2
DELTA = 4.0
MAX_BRAKING_IMPOSED = 2.0  # MOBIL: no change that needs harder braking than this

MAX_SLOWER_MS = 20.0 * KPH  # a car just behind the blind spot at the speed limit would brake by about 2 m/s^2 for this
MATCH_DECEL = 1.2  # m/s^2 at most, to fall in behind a slower car in the other lane
OPEN_GAP_MS = 2.0  # make room behind a car ahead by going this much slower than it, not more
MATCH_GAIN = 0.5
LET_PASS_AFTER_S = 1.0  # a car that stays beside us this long is not passing by itself
LET_PASS_SLOWER_MS = 3.5
LET_PASS_DECEL = 0.8
CLEAR_AFTER_CAR_S = 2.5  # the car that was beside us is now close ahead. Without the detector only time makes room
LET_PASS_MAX_S = 10.0  # still beside us after this: it is not faster than us, so falling back does not help
LET_PASS_LANE_END = 1.5  # times as much, as soon as our lane is seen to end
PASS_WITHIN_S = 4.0  # a slower car that we have left behind by then is not worth braking for
PASS_ROOM_M = 17.0  # its length, and Tesla's zone behind us
LANE_END_DECEL_START = 1.3
LANE_END_DECEL_MAX = 2.0
LANE_END_MARGIN_M = 10.0
JERK = 1.0  # m/s^3, this is never urgent
ACCEL_LIMIT = 2.0  # the car never gets more than this, so a higher limit does nothing
MIN_SPEED_MS = 8.94  # desire_helper does not change lanes below 20 mph

# DAS_status.DAS_autoLaneChangeState: the sides on which Tesla sees a lane that it could use. On recorded drives it sometimes
# said so while the blind spot warning was on, and once it came 1.4 s late. So it can only speak against a change.
TESLA_LANE = {"left": (6, 8)}
BLIND_SPOT_UNAVAILABLE = 3


def idm_accel(v: float, v_want: float, gap: float | None = None, v_front: float = 0.0) -> float:
  """Acceleration of the Intelligent Driver Model behind a car `gap` meters ahead, bumper to bumper."""
  accel = ACC_MAX * (1.0 - (max(v, 0.0) / max(v_want, 0.1)) ** DELTA)
  if gap is not None:
    wanted = DISTANCE_WANTED + v * TIME_WANTED + v * (v - v_front) / (2.0 * math.sqrt(-ACC_MAX * ACC_MIN))
    accel -= ACC_MAX * (max(0.0, wanted) / max(gap, 0.5)) ** 2
  return accel


@dataclass(frozen=True)
class FrontCar:
  gap: float  # bumper to bumper
  v: float


@dataclass
class GapInputs:
  dt: float
  v_ego: float
  a_ego: float
  v_want: float  # cruise speed, already limited
  indicator: str = "none"  # left, right or none
  occupied: bool = False  # on the side of the indicator
  known: bool = False  # Tesla's warning for that side is arriving
  front: FrontCar | None = None  # the next car ahead in the lane on that side
  front_measured: bool = False  # the object detector is running, so no front car means that there is none close
  speed_limit: float = 0.0  # m/s, 0 when unknown
  lane_end_m: float = math.inf
  must_move: bool = False  # for the route, or joining a road: waiting for a better moment does not help
  changing: bool = False


@dataclass
class GapPlan:
  hold: bool = False  # the indicator alone must not start the change now
  a_max: float = math.inf
  advisory: str = ""


@dataclass
class GapChooser:
  _occupied_s: float = 0.0
  _clear_s: float = math.inf  # since a car was beside us
  _v_start: float = 0.0
  _passing: bool = False  # the car beside us is one that we are overtaking
  _stopping: bool = False  # our lane ends and there is no gap
  _a: float | None = None  # the limit now, None while there is none
  _side: str = "none"

  def reset(self) -> None:
    self.__init__()

  def _new_side(self, side: str) -> None:
    self._side, self._occupied_s, self._clear_s, self._passing = side, 0.0, math.inf, False

  def update(self, inp: GapInputs) -> GapPlan:
    plan = GapPlan()
    wishes: list[float] = []
    side = inp.indicator if inp.indicator in ("left", "right") else "none"
    if side != self._side:
      self._new_side(side)
    if side != "none" and inp.v_ego >= MIN_SPEED_MS:
      self._choose(inp, plan, wishes)
    if side != "none" and not inp.changing and (plan.hold or inp.v_ego < MIN_SPEED_MS) and math.isfinite(inp.lane_end_m):
      need = inp.v_ego ** 2 / (2.0 * max(inp.lane_end_m - LANE_END_MARGIN_M, 1.0))
      if need > (LANE_END_DECEL_MAX if self._passing else LANE_END_DECEL_START) or self._stopping:
        self._stopping = True
        wishes.append(-min(need, LANE_END_DECEL_MAX))
        plan.advisory = "Lane ends, no gap: be ready to take over"
    else:
      self._stopping = False
    plan.a_max = self._smooth(inp, min(wishes, default=math.inf))
    return plan

  def _choose(self, inp: GapInputs, plan: GapPlan, wishes: list[float]) -> None:
    ends = math.isfinite(inp.lane_end_m)
    self._clear_s = 0.0 if inp.occupied else self._clear_s + inp.dt
    a_front = math.inf
    if inp.front is not None:
      a_front = idm_accel(inp.v_ego, inp.v_want, inp.front.gap, inp.front.v)
      slower_by = inp.v_ego - inp.front.v
      soon = slower_by > OPEN_GAP_MS and (inp.front.gap + PASS_ROOM_M) / slower_by < PASS_WITHIN_S
      self._passing = not inp.changing and (soon or (slower_by > MAX_SLOWER_MS and not ends and not inp.must_move))
      if not self._passing:
        wishes.append(max(a_front, -MATCH_DECEL, MATCH_GAIN * (inp.front.v - OPEN_GAP_MS - inp.v_ego)))
    if inp.changing:
      self._occupied_s = 0.0
      if not inp.front_measured:
        wishes.append(0.0)  # nobody can say how close the next car in that lane is, so at least do not speed up towards it
      return

    slower = inp.speed_limit - inp.v_ego if inp.indicator == "left" and not inp.must_move and inp.speed_limit > 0.0 else 0.0
    if inp.front is not None:
      slower = min(slower, max(0.0, inp.front.v - inp.v_ego))  # that lane is not moving at the limit either
    waiting = f"Waiting for a gap on the {inp.indicator}"
    too_close = a_front < -MAX_BRAKING_IMPOSED or (self._passing and inp.front is not None)
    just_passed = not inp.front_measured and self._clear_s < CLEAR_AFTER_CAR_S
    if not inp.known:
      plan.hold, plan.advisory = True, "Blind spot warning missing: check, then nudge"
    elif inp.occupied or too_close or just_passed:
      plan.hold, plan.advisory = True, waiting
    elif slower > MAX_SLOWER_MS:
      plan.hold, plan.advisory = True, "Slower than traffic: check, then nudge"

    if inp.known and inp.occupied:
      if self._occupied_s == 0.0:
        self._v_start = inp.v_ego
      self._occupied_s += inp.dt
      # Falling back next to a queue that nothing measures only ends beside its next car, so do it only when we have to
      more = LET_PASS_LANE_END if ends else 1.0
      waited = LET_PASS_AFTER_S / more < self._occupied_s < LET_PASS_MAX_S
      if waited and not self._passing and (ends or inp.front_measured):
        v_pass = max(self._v_start - LET_PASS_SLOWER_MS * more, MIN_SPEED_MS + 1.0)  # slower than that and no change is possible
        wishes.append(max(-LET_PASS_DECEL * more, MATCH_GAIN * (v_pass - inp.v_ego)))
    else:
      self._occupied_s = 0.0
      if plan.hold and self._a is not None:
        wishes.append(0.0)  # the car has just passed: do not catch up with it again

  def _smooth(self, inp: GapInputs, want: float) -> float:
    """Comes in from the present acceleration and fades out again, so that the planner never sees a step."""
    if self._a is None:
      if want >= max(inp.a_ego, 0.0) + JERK * inp.dt:
        return math.inf
      self._a = min(ACCEL_LIMIT, max(inp.a_ego, -MATCH_DECEL))
    self._a = min(self._a + JERK * inp.dt, max(self._a - JERK * inp.dt, want))
    if self._a >= ACCEL_LIMIT:
      self._a = None
      return math.inf
    return self._a


def front_car(tracks: Sequence, lines_x: Sequence[float], inner_y: Sequence[float], outer_y: Sequence[float]) -> FrontCar | None:
  """
  The next vehicle ahead between our lane line and the one beyond it. Lines are as in modelV2, positive to the right,
  tracks as in helioraObjectTracks, positive to the left.
  """
  if not len(lines_x) or len(lines_x) != len(inner_y) or len(lines_x) != len(outer_y):
    return None
  best = None
  for tr in tracks:
    if str(getattr(tr, "class")) != "vehicle" or not tr.dRel > 0.0:
      continue
    y, inner, outer = -tr.yRel, float(np.interp(tr.dRel, lines_x, inner_y)), float(np.interp(tr.dRel, lines_x, outer_y))
    if min(inner, outer) < y < max(inner, outer) and (best is None or tr.dRel - RADAR_TO_CAMERA < best.gap):
      best = FrontCar(max(0.0, float(tr.dRel) - RADAR_TO_CAMERA), float(tr.vLead))
  return best


class FrontTracker:
  """
  Smooths the next car ahead in a lane. The detector's distance jumps by several meters from one look to the next, and its
  speed comes from those distances, so both are estimated again here (an alpha-beta filter), and kept through short gaps.
  """
  ALPHA, BETA = 0.1, 0.03  # per cycle of 50 ms
  KEEP_S = 1.0
  CONFIRM_S = 0.3
  JUMP_M, JUMP = 8.0, 0.3  # further off than this is another car

  def __init__(self) -> None:
    self.car: FrontCar | None = None
    self.seen_s = self.lost_s = 0.0

  def update(self, raw: FrontCar | None, v_ego: float, dt: float) -> FrontCar | None:
    if self.car is not None:
      gap, v = self.car.gap + (self.car.v - v_ego) * dt, self.car.v
      if raw is not None:
        error = raw.gap - gap
        if abs(error) > max(self.JUMP_M, self.JUMP * gap):
          self.car = None
        else:
          self.car = FrontCar(max(0.0, gap + self.ALPHA * error), max(0.0, v + self.BETA * error + 0.02 * (raw.v - v)))
          self.seen_s, self.lost_s = self.seen_s + dt, 0.0
      else:
        self.lost_s += dt
        self.car = FrontCar(max(0.0, gap), v) if self.lost_s < self.KEEP_S else None
    if self.car is None:
      self.car, self.seen_s, self.lost_s = raw, 0.0, 0.0
    return self.car if self.seen_s >= self.CONFIRM_S else None


# A lane that ends: our two lane lines run together
NARROW = 0.6  # of the present width, where the car no longer fits
WIDTH_MIN_M, WIDTH_MAX_M = 2.8, 4.6
LANE_END_RANGE_M = 180.0
LANE_END_CONFIRM_S = 1.0
LANE_END_LOST_S = 1.0
LANE_END_NEAR_M, LANE_END_NEAR_LOST_S = 50.0, 6.0  # within the taper the lane is too narrow to be measured again
LINE_PROB = 0.6


def lane_end_m(lines_x: Sequence[float], left_y: Sequence[float], right_y: Sequence[float], probs: Sequence[float]) -> float:
  """Distance to where our lane gets too narrow for the car, inf when it doesn't."""
  if len(probs) < 4 or min(probs[1], probs[2]) < LINE_PROB or not len(lines_x) or not len(lines_x) == len(left_y) == len(right_y):
    return math.inf
  x, width = np.asarray(lines_x), np.asarray(right_y) - np.asarray(left_y)
  here = float(width[0])
  if not WIDTH_MIN_M <= here <= WIDTH_MAX_M:
    return math.inf
  narrow = np.nonzero((width < NARROW * here) & (x < LANE_END_RANGE_M))[0]
  return float(x[narrow[0]]) if len(narrow) else math.inf


@dataclass
class LaneEnd:
  """Confirms the end of the lane over time, and carries its distance along with the car."""
  distance_m: float = math.inf
  _seen_s: float = 0.0
  _lost_s: float = 0.0
  _raw: list[float] = field(default_factory=list)

  def update(self, raw_m: float, v_ego: float, dt: float) -> float:
    step = v_ego * dt
    self._raw = [d - step for d in self._raw]
    if math.isfinite(raw_m):
      self._raw = [*self._raw[-19:], raw_m]
      self._seen_s, self._lost_s = self._seen_s + dt, 0.0
    else:
      self._lost_s += dt
      if self._lost_s > (LANE_END_NEAR_LOST_S if self.distance_m < LANE_END_NEAR_M else LANE_END_LOST_S) or not self._raw:
        self._raw, self._seen_s = [], 0.0
    # The point must stay where it is on the road, or it is only the lines flickering
    steady = len(self._raw) >= 10 and float(np.std(self._raw)) < 0.15 * max(float(np.median(self._raw)), 20.0)
    self.distance_m = max(0.0, float(np.median(self._raw))) if self._seen_s >= LANE_END_CONFIRM_S and steady else math.inf
    return self.distance_m
