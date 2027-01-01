"""Speed on a road without lane markings: slow for tight gaps, stop where there is no room, don't outrun what is seen.

On a road without a center line the rules of who is where are up to the drivers, and the room that is left decides. An
oncoming car, a parked car or a cart take their part of the free road alike, so this needs no guess of what they are up to:
it slows down with the room beside them, and where a car can't fit it stops, waits, and drives on once the road is free.
The rules follow Autoware's obstacle_slow_down and bidirectional_traffic (Apache-2.0), but no code is taken from it. The
speeds are what the faster human drivers in Argoverse 2 did in gaps of the same width.

This can only lower the planner's acceleration. It brakes gently, so everything that must stop the car still has to.
"""
import numpy as np

from openpilot.selfdrive.controls.lib.keep_right import LEAD_MARGIN, NearestLead
from openpilot.selfdrive.heliora.road_vision import DISTANCES

CLEAR_LINE_PROB = 0.5
MAX_SPEED = 20.0         # m/s
MAX_SCAN_AGE = 1.5       # s
CONFIRM_TIME = 0.5       # s
SCAN_MEMORY = 2.5        # s, there are two looks a second

GAP_WIDTHS = (2.3, 3.0, 4.0, 5.0, 6.5)    # m of free road, the car is 2.1 m wide with its mirrors
GAP_SPEEDS = (4.0, 6.0, 7.5, 9.5, 17.0)  # m/s
GAP_RANGE = 30.0         # m
FAR_ALLOWANCE = 0.05     # m per m beyond 10 m. A cell of the road model gets wider, and a cell with a car in it isn't free
CELL = 3.0               # m along the road
MIN_LOOKS = 3             # one look has one or two points in a cell
MIN_SCANS = 3

UNSEEN_SPEED = 9.0       # m/s, no edge on either side: an open area or a wide junction
SEEN_FAR = 34.0          # m, the free road goes on
END_JUMP = (-12.0, 4.0)  # m along the road between looks. What stands there may come closer, but it doesn't run away or appear from nowhere
ONCOMING_SPEED = 2.0     # m/s
CLEAR_BEYOND = 4.0       # m, the road is free again once it is seen free this far past the spot
GAS_PAUSE = 5.0          # s, the driver knows better
END_MARGIN = 5.0         # m
STOP_ROOM = 2.0          # m, don't creep closer
END_SPEED = 5.0          # m/s, the road may only look different there, such as sand or a shadow
LEAD_END_MARGIN = 10.0   # m, the car ahead has its own rules

START_DECEL = 0.7        # m/s^2, not worth braking below this
KEEP_DECEL = 0.3
MAX_DECEL = 1.5
BLOCK_LOOKS = 2
STOP_MAX_DECEL = 3.0      # once BLOCK_LOOKS + 1 looks agree
BRAKE_JERK = 2.0         # m/s^3
RELEASE_JERK = 1.0
NO_LIMIT = 10.0          # m/s^2


def decel_to(v_ego: float, speed: float, distance: float) -> float:
  return max(0.0, (v_ego ** 2 - speed ** 2) / (2.0 * max(distance, 1.0)))


class FreeRoadSpeed:
  def __init__(self, dt: float) -> None:
    self.dt = dt
    self.reset()

  def reset(self) -> None:
    self.travelled = 0.0
    # age, travelled when it was taken, distances, widths, end of the free road, whether something stands there
    self.looks: list[tuple[float, float, np.ndarray, np.ndarray, float, bool]] = []
    self.lead = NearestLead()
    self.unmarked_for = 0.0
    self.braking = False
    self.accel = NO_LIMIT
    self.reason = ""
    self.should_stop = False
    self.blocked_at: float | None = None  # on the same scale as travelled
    self.closing = 0.0
    self.block_looks = 0
    self.paused_for = 0.0

  def add_scan(self, distances, left, right, clear_to: float, blocked_by_object: bool, age: float, v_ego: float) -> None:
    """A new look at the road, taken age seconds ago."""
    if age < MAX_SCAN_AGE:
      widths = np.asarray(right, dtype=float) - np.asarray(left, dtype=float)
      widths += FAR_ALLOWANCE * np.maximum(np.asarray(distances) - 10.0, 0.0)
      widths = np.where(np.asarray(distances) < min(self.lead.distance - LEAD_MARGIN, GAP_RANGE), widths, np.nan)
      self.block_looks = self.block_looks + 1 if blocked_by_object and clear_to < SEEN_FAR else 0
      self.looks.append((age, self.travelled - v_ego * age, np.asarray(distances, dtype=float), widths, clear_to, blocked_by_object))

  def update(self, model, v_ego: float, gas_pressed: bool = False) -> float:
    """Returns the highest acceleration it allows."""
    self.paused_for = GAS_PAUSE if gas_pressed else self.paused_for - self.dt
    if self.paused_for > 0.0:
      paused_for = self.paused_for
      self.reset()
      self.paused_for = paused_for
      return NO_LIMIT
    self.travelled += v_ego * self.dt
    self.lead.update(model, self.dt)
    self.looks = [(look[0] + self.dt, *look[1:]) for look in self.looks if look[0] < SCAN_MEMORY]
    unmarked = len(model.laneLineProbs) == 4 and max(model.laneLineProbs) < CLEAR_LINE_PROB and v_ego < MAX_SPEED
    self.unmarked_for = self.unmarked_for + self.dt if unmarked else 0.0

    decel, limit, self.reason, self.should_stop = 0.0, MAX_DECEL, "", False
    if self.unmarked_for > CONFIRM_TIME and len(self.looks) >= MIN_SCANS:
      decel, limit, self.reason = max(self._gaps(v_ego), self._end(v_ego), key=lambda need: need[0])
    self.braking = decel > (KEEP_DECEL if self.braking else START_DECEL)
    if not self.braking:
      self.reason = ""

    wanted = -min(decel, limit) if self.braking else NO_LIMIT
    if wanted < self.accel:
      self.accel = max(wanted, min(self.accel, 0.0) - BRAKE_JERK * self.dt)
    elif self.accel < 0.0:
      self.accel = min(wanted, self.accel + RELEASE_JERK * self.dt)
    else:
      self.accel = wanted
    self.should_stop = self.reason == "blocked" and v_ego < 0.5
    return self.accel

  def _gaps(self, v_ego: float) -> tuple[float, float, str]:
    ahead = np.concatenate([distances + travelled - self.travelled for _, travelled, distances, *_ in self.looks])
    widths = np.concatenate([look[3] for look in self.looks])
    seen = np.isfinite(widths) & (ahead > 0.0)
    cells, widths = (ahead[seen] // CELL).astype(int), widths[seen]
    need = 0.0
    for cell in np.unique(cells):
      here = widths[cells == cell]
      if len(here) >= MIN_LOOKS:
        need = max(need, decel_to(v_ego, float(np.interp(np.median(here), GAP_WIDTHS, GAP_SPEEDS)), (cell + 0.5) * CELL))
    return need, MAX_DECEL, "narrow gap"

  def _end(self, v_ego: float) -> tuple[float, float, str]:
    last = self.looks[-MIN_SCANS:]
    ends = np.array([clear_to + travelled for _, travelled, _, _, clear_to, _ in last])
    self._follow_block(last[-BLOCK_LOOKS:], ends[-BLOCK_LOOKS:])
    if self.blocked_at is not None:
      # An oncoming car keeps its speed, and so does this one until they meet. Then stop, and stand until the road is free.
      room = (self.blocked_at - self.travelled) * v_ego / (v_ego + self.closing) if v_ego > 0.1 else self.blocked_at - self.travelled
      need = decel_to(v_ego, 0.0, room - END_MARGIN)
      limit = STOP_MAX_DECEL if self.block_looks > BLOCK_LOOKS else MAX_DECEL
      return max(need, START_DECEL + 0.1) if room < END_MARGIN + STOP_ROOM else need, limit, "blocked"
    if not any(np.isfinite(look[3]).any() for look in self.looks):
      return decel_to(v_ego, UNSEEN_SPEED, 3.0 * v_ego), 1.0, "no road edges"
    if self._steady(last, ends) and not last[-1][5]:
      return decel_to(v_ego, END_SPEED, float(np.median(ends)) - self.travelled - END_MARGIN), 1.0, "free road ends"
    return 0.0, MAX_DECEL, ""

  def _steady(self, last: list, ends: np.ndarray) -> bool:
    """The last looks agree on where the free road ends, and it isn't at the car ahead."""
    jumps = np.diff(ends)
    return all(0.0 < look[4] < SEEN_FAR for look in last) and END_JUMP[0] < jumps.min() and jumps.max() < END_JUMP[1] and \
      self.lead.distance > np.median(ends) - self.travelled + LEAD_END_MARGIN

  def _follow_block(self, last: list, ends: np.ndarray) -> None:
    """Remember where something stands in the way, also when it is too close to be seen, until the road is seen free there."""
    if self._steady(last, ends) and all(look[5] for look in last):
      closing = (ends[0] - ends[-1]) / max(last[0][0] - last[-1][0], self.dt)
      self.closing = closing if closing > ONCOMING_SPEED else 0.0
      self.blocked_at = float(ends[-1]) - self.closing * last[-1][0]
    elif self.blocked_at is not None:
      self.blocked_at -= self.closing * self.dt
      if self.lead.distance < np.inf or min(ends[-2:]) > max(self.blocked_at, self.travelled + DISTANCES[0]) + CLEAR_BEYOND:
        self.blocked_at = None
