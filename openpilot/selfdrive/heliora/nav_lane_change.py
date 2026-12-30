"""
Route-driven lane changes for Heliora: exits, forks, turns and roundabout lanes.

Pure logic, no cereal or params, right-hand traffic.

The car's indicators cannot be commanded from the comma harness: panda only lets
DAS_steeringControl, DAS_control and APS_eacMonitor through. So "signaling" here means
asking the driver for the indicator early, asking again if they forget, and never moving
across a line until it is on. If the indicator never comes, the car stays in its lane and
the maneuver is given up. It is never forced late.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import StrEnum

# Time budget for one lane change: driver reacts, the car crosses, and it settles again.
CHANGE_BUDGET_S = 12.0
DEFAULT_CHANGES = 4  # lanes to allow for when the lane count is unknown
HORIZON_MIN_M = 150.0
HORIZON_MAX_M = 2000.0

# Inside this zone it is too late to start a change without cutting across the gore or a solid line.
COMMIT_TIME_S = 3.0
COMMIT_MIN_M = 40.0

SETTLE_S = 3.0            # gap between consecutive lane changes
EDGE_CONFIRM_S = 1.0      # a neighboring lane must be gone this long to count as the outermost lane
LANE_CONFIRM_S = 0.3      # and seen this long to be offered again
REMIND_EVERY_S = 8.0
MAX_REMINDERS = 3
CHIME_GAP_S = 3.0         # never chime more often than this, whatever the reason
URGENT_PER_CHANGE_S = 7.0

SIGNAL_TIME_S = 5.0       # ask for the indicator this long before the maneuver itself
SIGNAL_MIN_M = 60.0
EXIT_SIGNAL_DECEL = 1.5   # for an exit also leave room to slow down, which waits for the indicator
EXIT_SIGNAL_REACT_S = 2.0
DESIRE_TIME_S = 4.0
TURN_DESIRE_MAX_MS = 14.0
LANE_CHANGE_MIN_MS = 8.94  # desire_helper does not start a change below 20 mph

# Leaving a roundabout: signal right once past the exit before ours, never earlier.
# Share of the arc between entry and exit that lies after that previous exit, for exits a quarter turn apart.
ROUNDABOUT_LAST_ARC = {"right": 1.0, "none": 1.0 / 2.0, "left": 1.0 / 3.0, "uturn": 1.0 / 4.0}
ROUNDABOUT_SIGNAL_MIN_M = 15.0
ROUNDABOUT_SIGNAL_MAX_M = 100.0

EXIT_SPEED_MS = 60.0 / 3.6
TURN_SPEED_MS = 30.0 / 3.6
APPROACH_DECEL_START = 1.2  # wait until this much braking is needed, to stay out of traffic's way
APPROACH_DECEL_MAX = 1.8

NEW_MANEUVER_JUMP_M = 100.0

# Neighbour-lane geometry
LANE_WIDTH_MIN_M = 2.6
LANE_WIDTH_MAX_M = 4.8
SHOULDER_WIDTH_MAX_M = 3.3
EDGE_STD_MAX = 0.5


class Kind(StrEnum):
  NONE = "none"
  TURN = "turn"
  EXIT = "exit"
  FORK = "fork"
  MERGE = "merge"
  ROUNDABOUT = "roundabout"
  ROUNDABOUT_EXIT = "roundabout exit"
  RIGHT_EXIT = "right exit"  # separate exit for right turns, just before a roundabout
  THROUGH = "through"  # straight on, only relevant with lane guidance


class Phase(StrEnum):
  IDLE = "idle"
  WAIT_INDICATOR = "waitIndicator"
  READY = "ready"            # indicator on, the change may start
  CHANGING = "changing"
  SETTLING = "settling"
  BLOCKED = "blocked"
  IN_POSITION = "inPosition"
  MISSED = "missed"


@dataclass(frozen=True)
class Lane:
  """One lane from route guidance, listed left to right. `active` lanes serve the route."""
  active: bool
  directions: tuple[str, ...] = ()


@dataclass
class NavLaneInputs:
  t: float = 0.0
  v_ego: float = 0.0
  maneuver_type: str = ""
  modifier: str = ""
  desire: str = "none"  # side fallback for sources without a modifier (Tesla map CAN)
  distance_m: float = float("inf")
  lanes: tuple[Lane, ...] = ()
  lane_left: bool = False
  lane_right: bool = False
  left_occupied: bool = False
  right_occupied: bool = False
  no_lane_change: bool = False
  left_indicator: bool = False
  right_indicator: bool = False
  driver_steer: str = "none"  # side the driver is pushing the wheel towards
  lane_change_active: bool = False


@dataclass
class NavLanePlan:
  kind: Kind = Kind.NONE
  phase: Phase = Phase.IDLE
  proposal: str = "none"
  desire: str = "none"
  advisory: str = ""
  chime: bool = False
  missed: bool = False
  a_approach: float = float("inf")  # ceiling on acceleration while slowing for the maneuver
  hold_other_changes: bool = False  # the route owns lane choice, so no overtakes


def classify(maneuver_type: str | None, modifier: str | None, desire: str | None = "none") -> tuple[Kind, str]:
  """Return the maneuver kind and the side ("left", "right" or "none") it leaves on."""
  t = (maneuver_type or "").lower().strip()
  m = (modifier or "").lower().strip()
  d = (desire or "").lower()
  side = "none"
  if "uturn" in m or "u-turn" in m or t == "uturn":
    side = "left"  # right-hand traffic: U-turns are made from the left lane
  elif m:
    side = "left" if "left" in m else "right" if "right" in m else "none"
  elif d.endswith(("left", "right")):
    side = "left" if d.endswith("left") else "right"

  if t in ("exit roundabout", "exit rotary"):
    return Kind.ROUNDABOUT_EXIT, "right"
  if "roundabout" in t or "rotary" in t:
    # A slight modifier is still the straight-on exit.
    # Without a modifier, "keepRight" is how desire_to_nav spells straight on.
    if "slight" in m or (not m and d.startswith("keep")):
      side = "none"
    return Kind.ROUNDABOUT, side
  if t == "merge":
    return (Kind.MERGE, side) if side != "none" else (Kind.NONE, "none")
  if "ramp" in t or t == "exit":
    # Exits leave on the right unless the route says otherwise.
    return Kind.EXIT, side if side != "none" else "right"
  if t == "fork":
    return (Kind.FORK, side) if side != "none" else (Kind.THROUGH, "none")
  if t in ("turn", "end of road", "uturn") or (t == "continue" and side != "none" and "slight" not in m):
    return (Kind.TURN, side) if side != "none" else (Kind.THROUGH, "none")
  if t in ("", "arrive", "depart"):
    return Kind.NONE, "none"
  return Kind.THROUGH, "none"


def roundabout_lane_goes(lanes: tuple[Lane, ...]) -> list[str]:
  """
  Where each lane, from the left, may take a two or three lane roundabout.

  Left goes left or straight, right goes right or straight, and a center lane only straight. The arrows on the right
  lane tell two variants apart:
  * right only: the roundabout has one lane fewer after it, so the right lane may not go straight anymore.
  * straight only: a separate exit on the right takes the right turns, so the roundabout itself may not be used for them.
  """
  right = set(lanes[-1].directions)
  active = [lane.active for lane in lanes]
  if right == {"straight"}:
    last = "straight only"
  elif right == {"right"} or (any(active) and not active[-1]):
    last = "right only"
  else:
    last = "right or straight"
  return ["left or straight", *["straight only"] * (len(lanes) - 2), last]


def has_right_exit(lanes: tuple[Lane, ...]) -> bool:
  """A separate exit before the roundabout takes the right turns."""
  return len(lanes) in (2, 3) and roundabout_lane_goes(lanes)[-1] == "straight only"


def roundabout_lanes(lanes: tuple[Lane, ...], side: str) -> list[int]:
  """
  Lanes, counted from the left, that may take a roundabout towards `side` ("none" is straight on).
  Road markings from the route guidance win if they leave none of the lanes the rules allow.
  """
  active = [i for i, lane in enumerate(lanes) if lane.active]
  if len(lanes) not in (2, 3):
    return active
  if side == "right":
    return [len(lanes) - 1]  # also the lane that leads to a separate right exit
  way = "left" if side == "left" else "straight"
  rule = [i for i, goes in enumerate(roundabout_lane_goes(lanes)) if way in goes]
  return [i for i in rule if i in active] or active or rule


def commit_distance_m(v_ego: float) -> float:
  return max(COMMIT_MIN_M, max(v_ego, 0.0) * COMMIT_TIME_S)


def planning_horizon_m(v_ego: float, changes: int) -> float:
  d = commit_distance_m(v_ego) + max(changes, 1) * CHANGE_BUDGET_S * max(v_ego, 0.0)
  return min(HORIZON_MAX_M, max(HORIZON_MIN_M, d))


def adjacent_lane_ok(line_y: float, outer_y: float, edge_y: float | None = None, edge_std: float | None = None) -> bool:
  """
  Is the space between the ego lane line and the next line out a drivable lane?

  All offsets share one sign convention. A paved shoulder also has a line on each side, and on UAE
  highways it is about 3 m wide, so reject narrow space whose outer line is the road edge itself.
  """
  if not (math.isfinite(line_y) and math.isfinite(outer_y)):
    return False
  width = abs(outer_y - line_y)
  if not LANE_WIDTH_MIN_M <= width <= LANE_WIDTH_MAX_M:
    return False
  if edge_y is None or not math.isfinite(edge_y) or edge_std is None or not edge_std < EDGE_STD_MAX:
    return True
  to_edge = abs(edge_y) - abs(line_y)
  if to_edge < LANE_WIDTH_MIN_M:
    return False
  return not (abs(edge_y - outer_y) < 0.6 and width < SHOULDER_WIDTH_MAX_M)


def signal_distance_m(kind: Kind, v_ego: float) -> float:
  """How far before the maneuver to ask for the indicator."""
  v = max(v_ego, 0.0)
  d = max(SIGNAL_MIN_M, v * SIGNAL_TIME_S)
  if kind == Kind.EXIT:
    d = max(d, (v * v - EXIT_SPEED_MS ** 2) / (2.0 * EXIT_SIGNAL_DECEL) + v * EXIT_SIGNAL_REACT_S)
  return d


def format_distance(distance_m: float) -> str:
  if distance_m >= 1000.0:
    return f"{distance_m / 1000.0:.1f} km"
  step = 50.0 if distance_m >= 200.0 else 10.0
  return f"{max(10, int(math.floor(distance_m / step) * step))} m"


@dataclass
class Steady:
  """
  A boolean that flips once enough evidence against its value has built up, on_s or off_s of it.
  Single wrong frames only slow that down, so a wrong first reading cannot get stuck on a flickering lane line.
  """
  on_s: float
  off_s: float
  value: bool | None = None
  _level: float = 0.0  # 0 is surely false, 1 surely true
  _last_t: float = 0.0

  def update(self, raw: bool, t: float) -> bool:
    if self.value is None:
      self.value, self._level = raw, float(raw)
    else:
      dt = max(0.0, t - self._last_t)
      full_s = self.on_s if raw else self.off_s
      step = dt / full_s if full_s > 0.0 else 1.0
      self._level = min(1.0, self._level + step) if raw else max(0.0, self._level - step)
      if self._level in (0.0, 1.0):
        self.value = self._level == 1.0
    self._last_t = t
    return self.value


def _steady_lane() -> Steady:
  return Steady(LANE_CONFIRM_S, EDGE_CONFIRM_S)


@dataclass
class NavLaneChangePlanner:
  _key: tuple[Kind, str] = (Kind.NONE, "none")
  _last_distance: float = float("inf")
  _missed: bool = False
  _committed: bool = False  # inside the commit zone the lane decision is final
  _changes_done: int = 0
  _lane_index: int | None = None
  _lane_count: int = 0
  _left: Steady = field(default_factory=_steady_lane)
  _right: Steady = field(default_factory=_steady_lane)
  _was_changing: bool = False
  _change_side: str = "none"
  _change_blocked: bool = False
  _settle_until: float = -math.inf
  _reminders: int = 0
  _last_chime: float = -math.inf
  _urgent_sent: bool = False
  _signal_reminders: int = 0
  _slowing: bool = False
  # Kept from the entry until the exit
  _roundabout_side: str = "left"
  _roundabout_missed: bool = False
  _roundabout_arc_m: float = 0.0

  def reset(self) -> None:
    self.__init__()

  def _start_maneuver(self, key: tuple[Kind, str]) -> None:
    self._key = key
    self._missed = False
    self._committed = False
    self._changes_done = 0
    self._reminders = 0
    self._urgent_sent = False
    self._signal_reminders = 0
    self._slowing = False

  def _track_change(self, inp: NavLaneInputs) -> None:
    if inp.lane_change_active:
      if not self._was_changing:
        self._change_side = "left" if inp.left_indicator else "right" if inp.right_indicator else "none"
      self._change_blocked = (inp.left_occupied and self._change_side == "left") or (inp.right_occupied and self._change_side == "right")
    elif self._was_changing:
      self._settle_until = inp.t + SETTLE_S
      self._reminders = 0
      self._urgent_sent = False
      # The neighbors are different after crossing a line, so measure them afresh.
      self._left, self._right = _steady_lane(), _steady_lane()
      if not self._change_blocked:
        self._changes_done += 1
        if self._lane_index is not None:
          self._lane_index += {"left": -1, "right": 1}.get(self._change_side, 0)
    self._was_changing = inp.lane_change_active

  def _track_index(self, lanes: tuple[Lane, ...], left: bool, right: bool, between_lanes: bool) -> None:
    n = len(lanes)
    if n != self._lane_count:
      self._lane_count, self._lane_index = n, None
    if not n or between_lanes:
      return  # neighbors seen while crossing belong to neither lane, and _track_change does the counting
    if not left and right:
      self._lane_index = 0
    elif not right and left:
      self._lane_index = n - 1
    elif not left and not right:
      self._lane_index = 0 if n == 1 else None
    elif n == 3:
      self._lane_index = 1
    elif self._lane_index is not None and not 0 < self._lane_index < n - 1:
      self._lane_index = None  # there are lanes on both sides, so the estimate was wrong

  def _target(self, inp: NavLaneInputs, kind: Kind, side: str, left: bool, right: bool) -> tuple[str, int, bool]:
    """Return (side to move to, changes to plan for, whether the position is known to be right)."""
    if kind in (Kind.MERGE, Kind.ROUNDABOUT_EXIT):
      return "none", 0, True
    if kind in (Kind.ROUNDABOUT, Kind.RIGHT_EXIT):
      active = roundabout_lanes(inp.lanes, side)
    else:
      active = [i for i, lane in enumerate(inp.lanes) if lane.active]
    if active and len(active) < len(inp.lanes):
      index = self._lane_index
      if index is not None:
        if index in active:
          return "none", 0, True
        goal = min(active, key=lambda i: abs(i - index))
        return ("left" if goal < index else "right"), abs(goal - index), False
      if kind == Kind.THROUGH:
        return "none", 0, False  # unknown lane, and going straight is not worth guessing
      return side, max(1, len(inp.lanes) - len(active)), False
    if active:
      return "none", 0, True  # every lane serves the route
    if side == "none":
      return "none", 0, True
    has_lane = left if side == "left" else right
    if not has_lane:
      return "none", 0, True
    if kind == Kind.FORK:
      # Without lane guidance the split point is unknown. One lane over is enough to ask for.
      return (side, 1, False) if self._changes_done == 0 else ("none", 0, True)
    return side, max(1, DEFAULT_CHANGES - self._changes_done), False

  def _chime(self, t: float) -> bool:
    self._last_chime = t
    return True

  def update(self, inp: NavLaneInputs) -> NavLanePlan:
    self._track_change(inp)
    left = self._left.update(bool(inp.lane_left), inp.t)
    right = self._right.update(bool(inp.lane_right), inp.t)

    kind, side = classify(inp.maneuver_type, inp.modifier, inp.desire)
    dist = inp.distance_m
    if kind == Kind.NONE or not math.isfinite(dist) or (kind == Kind.THROUGH and not inp.lanes):
      self._start_maneuver((Kind.NONE, "none"))
      self._last_distance = float("inf")
      return NavLanePlan()
    if (kind, side) != self._key or dist > self._last_distance + NEW_MANEUVER_JUMP_M:
      self._start_maneuver((kind, side))
      if kind == Kind.ROUNDABOUT_EXIT:
        self._roundabout_arc_m = max(dist, 0.0)
      else:
        self._roundabout_side, self._roundabout_missed = "left", False
    self._last_distance = dist
    dist = max(dist, 0.0)
    v = max(inp.v_ego, 0.0)
    if kind == Kind.ROUNDABOUT:
      self._roundabout_side = "uturn" if "uturn" in inp.modifier.lower() else side
      if side == "right" and has_right_exit(inp.lanes):
        # Take the separate exit. A car that ends up in the circle anyway may not turn right from there.
        kind = Kind.RIGHT_EXIT
        self._roundabout_missed = True

    self._track_index(inp.lanes, left, right, inp.lane_change_active or inp.t < self._settle_until)
    target, changes, in_position = self._target(inp, kind, side, left, right)
    commit = commit_distance_m(v)
    plan = NavLanePlan(kind=kind)

    # An overtake now would need a change back later, so stop offering them one change earlier.
    plan.hold_other_changes = dist <= planning_horizon_m(v, DEFAULT_CHANGES + 1)
    # Count the changes already made, or the car would pause between them on a wide road and run out of room.
    if dist > planning_horizon_m(v, changes + self._changes_done):
      return plan

    label = self._label(kind, side, dist)
    if kind in (Kind.ROUNDABOUT, Kind.RIGHT_EXIT):
      # Every lane has to slow for the circle, whether or not the car is in the right one.
      plan.a_approach = self._approach_accel(v, dist, TURN_SPEED_MS)

    if inp.lane_change_active:
      # The proposal is withdrawn while crossing, so desire_helper cannot chain into another change.
      plan.phase = Phase.CHANGING
      plan.advisory = label
      return plan

    if dist <= commit and not self._committed:
      self._committed = True
      if target != "none" and kind != Kind.FORK:
        self._missed = True
        plan.chime = self._chime(inp.t)
    if self._missed:
      plan.phase = Phase.MISSED
      plan.missed = True
      what = {Kind.EXIT: "Exit", Kind.TURN: "Turn", Kind.RIGHT_EXIT: "Right exit"}.get(kind, "Lane")
      plan.advisory = f"{what} missed: stay in this lane"
      if kind == Kind.ROUNDABOUT:
        self._roundabout_missed = True
        if len(inp.lanes) in (2, 3) and self._lane_index is not None:
          plan.advisory = f"Lane missed: this lane goes {roundabout_lane_goes(inp.lanes)[self._lane_index]}"
      return plan

    if target != "none" and not self._committed:
      self._propose(inp, plan, target, changes, dist, commit, label)
      return plan

    plan.phase = Phase.IN_POSITION if in_position else Phase.IDLE
    self._final(inp, plan, kind, side, dist, v, label)
    return plan

  def _propose(self, inp: NavLaneInputs, plan: NavLanePlan, target: str, changes: int, dist: float, commit: float, label: str) -> None:
    on, opposite = (inp.left_indicator, inp.right_indicator) if target == "left" else (inp.right_indicator, inp.left_indicator)
    occupied = inp.left_occupied if target == "left" else inp.right_occupied
    if inp.t < self._settle_until:
      plan.phase = Phase.SETTLING
      plan.advisory = label
      return
    if inp.no_lane_change:
      plan.phase = Phase.BLOCKED
      plan.advisory = f"{label}: no lane change here"
      return
    if opposite:
      # The driver has chosen the other way (or hazards are on). Do not argue.
      plan.advisory = label
      return
    if inp.v_ego < LANE_CHANGE_MIN_MS:
      plan.advisory = f"{label}: move to the {target} lane"
      return
    if occupied:
      plan.phase = Phase.BLOCKED
      plan.advisory = f"{label}: {target} lane occupied"
      return

    plan.proposal = target
    if on:
      plan.phase = Phase.READY
      plan.advisory = f"{label}: changing lane {target}"
      return

    # Waiting for the driver: ask, repeat a few times, then ask once more when time is short.
    plan.phase = Phase.WAIT_INDICATOR
    time_left = (dist - commit) / max(inp.v_ego, 0.1)
    urgent = time_left < changes * URGENT_PER_CHANGE_S
    plan.advisory = f"{label}: tap {target} indicator{' now' if urgent else ''}"
    since = inp.t - self._last_chime
    if self._reminders < MAX_REMINDERS and since >= (CHIME_GAP_S if self._reminders == 0 else REMIND_EVERY_S):
      self._reminders += 1
      self._urgent_sent = self._urgent_sent or urgent
      plan.chime = self._chime(inp.t)
    elif urgent and not self._urgent_sent and since >= CHIME_GAP_S:
      self._urgent_sent = True
      plan.chime = self._chime(inp.t)
    if inp.driver_steer == target:
      # The driver is moving over without signaling.
      plan.advisory = f"Indicator off: tap {target} indicator"
      if not plan.chime and since >= CHIME_GAP_S:
        plan.chime = self._chime(inp.t)

  def _final(self, inp: NavLaneInputs, plan: NavLanePlan, kind: Kind, side: str, dist: float, v: float, label: str) -> None:
    """In the right lane, or past the last chance to change: signal for and take the maneuver."""
    plan.advisory = label
    if kind == Kind.ROUNDABOUT_EXIT:
      self._leave_roundabout(inp, plan, dist, label)
      return
    if side == "none":
      if kind == Kind.ROUNDABOUT and inp.left_indicator != inp.right_indicator and dist <= max(SIGNAL_MIN_M, v * SIGNAL_TIME_S):
        # Straight on is not signaled at the entry. Right would tell others the car leaves at the first exit.
        plan.advisory = f"{label}: indicator off"
        if self._signal_reminders == 0 and inp.t - self._last_chime >= CHIME_GAP_S:
          self._signal_reminders = 1
          plan.chime = self._chime(inp.t)
      elif kind == Kind.ROUNDABOUT and not inp.lanes and inp.lane_left and not inp.lane_right:
        # Without lane guidance the car cannot know that the right lane ends after the roundabout.
        plan.advisory = f"{label}: check the right lane goes straight"
      return
    on, opposite = (inp.left_indicator, inp.right_indicator) if side == "left" else (inp.right_indicator, inp.left_indicator)
    if kind == Kind.TURN:
      plan.a_approach = self._approach_accel(v, dist, TURN_SPEED_MS)
    elif kind == Kind.EXIT:
      # A ramp is only certain once it is signaled. Never slow the main carriageway on a guess.
      if on and not opposite:
        plan.a_approach = self._approach_accel(v, dist, EXIT_SPEED_MS)
      else:
        self._slowing = False
    if on and not opposite:
      if dist <= max(SIGNAL_MIN_M, v * DESIRE_TIME_S):
        plan.desire = self._desire(kind, side, v)
      return
    signal_m = signal_distance_m(kind, v)
    if dist <= signal_m and not opposite:
      plan.advisory = f"{label}: tap {side} indicator"
      due = self._signal_reminders == 0 or (self._signal_reminders == 1 and dist <= signal_m / 2.0)
      if due and inp.t - self._last_chime >= CHIME_GAP_S:
        self._signal_reminders += 1
        plan.chime = self._chime(inp.t)

  def _leave_roundabout(self, inp: NavLaneInputs, plan: NavLanePlan, dist: float, label: str) -> None:
    if self._roundabout_missed:
      # The car entered in a lane that may not take this exit, so do not cut across to it.
      plan.advisory = "Leave where your lane goes"
      return
    window = min(ROUNDABOUT_SIGNAL_MAX_M, max(ROUNDABOUT_SIGNAL_MIN_M, self._roundabout_arc_m * ROUNDABOUT_LAST_ARC[self._roundabout_side]))
    if dist > window:
      return
    if inp.right_indicator:
      if not inp.left_indicator:
        plan.desire = "keepRight"
      return
    # A left indicator still on from the entry has to change to right, so ask then as well.
    plan.advisory = f"{label}: tap right indicator"
    due = self._signal_reminders == 0 or (self._signal_reminders == 1 and dist <= window / 2.0)
    if due and inp.t - self._last_chime >= CHIME_GAP_S:
      self._signal_reminders += 1
      plan.chime = self._chime(inp.t)

  @staticmethod
  def _desire(kind: Kind, side: str, v: float) -> str:
    if kind in (Kind.EXIT, Kind.FORK, Kind.MERGE, Kind.RIGHT_EXIT):
      return "keepLeft" if side == "left" else "keepRight"
    if v > TURN_DESIRE_MAX_MS:
      return "none"
    if kind == Kind.ROUNDABOUT:
      # Traffic circulates counter-clockwise. Entry always bears right, so a left exit must
      # never become a left turn into oncoming traffic.
      return "turnRight" if side == "right" else "keepRight"
    return "turnLeft" if side == "left" else "turnRight"

  def _approach_accel(self, v: float, dist: float, target: float) -> float:
    """Slow at a steady, comfortable rate to reach `target` at the maneuver, then hold it."""
    need = (v * v - target * target) / (2.0 * max(dist, 20.0))
    self._slowing = self._slowing or need > APPROACH_DECEL_START
    if not self._slowing:
      return float("inf")
    return -min(need, APPROACH_DECEL_MAX) if need > 0.0 else min(1.0, 0.5 * (target - v))

  @staticmethod
  def _label(kind: Kind, side: str, dist: float) -> str:
    where = format_distance(dist)
    if kind == Kind.EXIT:
      return f"Exit {side} in {where}"
    if kind == Kind.FORK:
      return f"Keep {side} in {where}"
    if kind == Kind.MERGE:
      return f"Merge {side} in {where}"
    if kind == Kind.TURN:
      return f"Turn {side} in {where}"
    if kind == Kind.ROUNDABOUT:
      return f"Roundabout in {where}"
    if kind == Kind.RIGHT_EXIT:
      return f"Right exit before the roundabout in {where}"
    if kind == Kind.ROUNDABOUT_EXIT:
      return "Leave the roundabout"
    return f"Continue straight in {where}"
