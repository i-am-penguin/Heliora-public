"""Moves to the right-hand side on a road without lane markings.

The driving model has no opinion about where to be on such a road. On recorded unmarked streets, started 1.5 m too far
to the left, it plans to come back by 0.2 m within 8 s. This measures the free road from kerb to kerb, or to the parked
cars, and nudges the car over until it is where human drivers keep, then leaves the steering to the model again.

It moves slowly, and only while both sides of the road are clearly seen. At junctions and in open areas one side opens
up, so it does nothing there. On a road with room for one car it only comes back to the middle. It moves to the left only to
undo its own move, when a parked car or a narrower road ahead leaves too little room on the right.
"""
import numpy as np

CLEAR_LINE_PROB = 0.5
MIN_SPEED = 3.0          # m/s
MAX_SPEED = 17.0         # m/s, the edges are seen up to 36 m ahead, too short to make room for a parked car above this
MAX_CURVATURE = 0.02     # 1/m, tighter is a junction or a roundabout

SCAN_MEMORY = 3.0        # s, there are two looks a second
MAX_SCAN_AGE = 1.5       # s
NEAR_DISTANCE = 3.0      # m
LOOKAHEAD_TIME = 4.0     # s
LOOKAHEAD_RANGE = (14.0, 36.0)  # m
MIN_POINTS = 10
MAX_SPREAD = 1.2         # m, no steady edge, e.g. a side street or open ground
TIGHT_SHARE = 20         # percent, stay clear of the narrow places ahead rather than weaving between parked cars

# The road model takes a pavement or a yard level with the road for road. The driving model's own edge doesn't, but it is rough.
MAX_EDGE_STD = 0.8       # m
EDGE_ALLOWANCE = 0.3     # m, it comes out too near rather than too far

# The car ahead in the same lane hides the edges and isn't one itself. A parked car is further to the side.
LEAD_MARGIN = 3.0        # m
LEAD_SIDE = 1.1          # m
LEAD_MEMORY = 1.0        # s

MIN_ROAD_WIDTH = 5.0     # m, narrower is one lane: stay in the middle
MAX_ROAD_WIDTH = 14.0    # m
# Where the car's center goes, as the distance from the right edge, by road width (both in m, straight lines in between).
# On his unmarked street the driver keeps the car's center a median 0.31 of the road width from the right edge (3.38 m on a
# 10.2 m road, p10-p90 0.25-0.40). Never nearer the edge than MIN_EDGE_DISTANCE and never further from it than one lane (3.5 m).
# Widths outside the table use its ends.
KEEP_RIGHT_RATIO = 0.31  # of the road width, from the right edge
KEEP_RIGHT_TABLE: tuple[tuple[float, float], ...] = (
  # road width, distance from the right edge
  (5.0, 1.90),
  (6.13, 1.90),
  (8.0, 2.48),
  (10.0, 3.10),
  (10.2, 3.16),
  (11.29, 3.50),
  (14.0, 3.50),
)
# Extra distance from the right edge by speed, added to the table. 0 keeps the same place at every speed.
KEEP_RIGHT_SPEED_TABLE: tuple[tuple[float, float], ...] = (
  # speed m/s, extra distance from the right edge m
  (0.0, 0.0),
  (17.0, 0.0),
)
START_ERROR = 0.35       # m
STOP_ERROR = 0.10        # m
CONFIRM_TIME = 1.0       # s
WIDTH_LOSS_RATE = 0.4    # m/s, an oncoming car hides part of the road for a moment, but the road is still there
LEFT_MEMORY = 3.0        # s

MIN_EDGE_DISTANCE = 1.9  # m, 0.9 m beside the car
MAX_EDGE_DISTANCE = 3.5  # m, one lane

# Parked cars on the right. The scans reach 36 m ahead but are half a second old, and far points are sparse, so a parked
# car is often first seen 15-25 m ahead. The free right edge is remembered (beside the car, where parked cars ahead don't
# reach) and carried along with the car by the left edge, which parked cars on the right don't move. When the right side
# ahead comes in by more than PARKED_DROP from that remembered edge, a parked car is there: keep PARKED_CLEARANCE from it.
NEAR_RANGE = 14.0        # m, the right edge beside the car
PARKED_DROP = 1.5        # m, parked cars stand about 2 m into the road
PARKED_POINTS = 2        # agreeing points, far scans have only a few
PARKED_BEFORE = 8.0      # m before the step that show the free edge
PARKED_LENGTH = 6.0      # m after the step
FAR_SINGLE_RANGE = 18.0  # m, a single point counts only beyond this
PARKED_SINGLE_DROP = 1.8 # m
PARKED_CLEARANCE = 2.1   # m from the car's center to the parked car, about 1.1 m beside it
EDGE_MEMORY = 4.0        # s without a free right edge before the remembered edge is forgotten
PARKED_HOLD = 1.5        # s a parked car is remembered after it was last seen, scans drop out
PARKED_GAIN = 1.2        # 1/s^2
MAX_PARKED_LAT_ACCEL = 0.55  # m/s^2
PARKED_SMOOTH_TIME = 0.15    # s, making room starts sooner; the 0.5 s smoothing is for moving over
STRETCH = 5.0            # m, about a car's length
NARROW_POINTS = 3        # measurements that agree on it
NARROW_ALLOWANCE = 0.4   # m
UNDO_TIME = 20.0         # s after moving over
PAUSE_TIME = 6.0         # s after making room for a parked car, there may be more of them
MIN_UNDO_TIME = 0.4      # s, shorter was a stray measurement

GAIN = 0.4               # 1/s^2
MAX_LAT_ACCEL = 0.3      # m/s^2
UNDO_GAIN = 3.0
MAX_UNDO_LAT_ACCEL = 1.0
MIN_AUTHORITY_SPEED = 5.0  # m/s, the curvature limit stops growing below this
SMOOTH_TIME = 0.5        # s


def target_edge_distance(road_width: float, v_ego: float, table=KEEP_RIGHT_TABLE, speed_table=KEEP_RIGHT_SPEED_TABLE) -> float:
  """Distance from the car's center to the right edge that keep-right aims for, within MIN_EDGE_DISTANCE and one lane."""
  base = float(np.interp(road_width, [w for w, _ in table], [d for _, d in table]))
  extra = float(np.interp(v_ego, [v for v, _ in speed_table], [d for _, d in speed_table]))
  return float(np.clip(base + extra, MIN_EDGE_DISTANCE, MAX_EDGE_DISTANCE))


def parked_step(x: np.ndarray, room: np.ndarray) -> float | None:
  """The room next to a parked car ahead, or None.

  While the car moves right, older points beside it were seen before the move and read wider than the newer points far
  ahead, so the far side looks narrower without anything being there. A parked car is different: a step. Just before it
  the edge is free, and from there on the edge is PARKED_DROP or more closer, over at least PARKED_LENGTH.
  """
  if len(room) < 2 * PARKED_POINTS + 2:
    return None
  order = np.argsort(x)
  x, room = x[order], room[order]
  best = None
  for k in range(PARKED_POINTS, len(x) - PARKED_POINTS + 1):
    if x[k] < NEAR_RANGE * 0.5:
      continue
    before = room[(x >= x[k] - PARKED_BEFORE) & (x < x[k])]
    after = room[(x >= x[k]) & (x < x[k] + PARKED_LENGTH)]
    if len(before) < PARKED_POINTS or len(after) < PARKED_POINTS:
      continue
    level = float(np.median(before))
    inside = np.sort(after)
    # The second closest point, so one stray point doesn't make a parked car.
    close = float(inside[PARKED_POINTS - 1])
    if level - close > PARKED_DROP and level - float(np.median(after)) > 0.5 * PARKED_DROP:
      best = close if best is None else min(best, close)
  if best is None:
    # Far ahead a parked car may be only one point. One point counts only if it is far ahead and far inside the edge
    # just before it, further than noise and the slow narrowing from moving right.
    for k in range(PARKED_POINTS, len(x)):
      if x[k] < FAR_SINGLE_RANGE:
        continue
      before = room[(x >= x[k] - PARKED_BEFORE) & (x < x[k])]
      if len(before) < PARKED_POINTS:
        continue
      if float(np.median(before)) - float(room[k]) > PARKED_SINGLE_DROP:
        best = float(room[k]) if best is None else min(best, float(room[k]))
  return best


class NearestLead:
  """The shortest distance to the car ahead in the same lane within the last second, because the scans arrive late."""
  def __init__(self) -> None:
    self.distance, self.age = np.inf, 0.0

  def update(self, model, dt: float) -> None:
    self.age += dt
    if self.age > LEAD_MEMORY:
      self.distance = np.inf
    path = model.position
    if not len(path.x) or len(path.x) != len(path.y):
      return
    for lead in model.leadsV3:
      if lead.prob > 0.5 and len(lead.x):
        side = abs(lead.y[0] - np.interp(lead.x[0], path.x, path.y))
        if side < LEAD_SIDE and lead.x[0] <= self.distance:
          self.distance, self.age = float(lead.x[0]), 0.0


class RoadSide:
  """One side of the road, collected from the last scans and moved along with the car."""
  def __init__(self) -> None:
    self.points = np.zeros((0, 3))  # x forward, y right, age

  def advance(self, distance: float, curvature: float, dt: float) -> None:
    turn = curvature * distance
    x, y = self.points[:, 0] - distance, self.points[:, 1]
    self.points = np.column_stack((x + turn * y, y - turn * x, self.points[:, 2] + dt))
    self.points = self.points[(self.points[:, 0] > NEAR_DISTANCE) & (self.points[:, 2] < SCAN_MEMORY)]

  def add(self, x: np.ndarray, y: np.ndarray, age: float, v_ego: float, curvature: float) -> None:
    seen = np.isfinite(x) & np.isfinite(y)
    scan = RoadSide()
    scan.points = np.column_stack((x[seen], y[seen], np.zeros(seen.sum())))
    scan.advance(v_ego * age, curvature, age)
    self.points = np.vstack((self.points, scan.points))

  def room(self, model_path, lookahead: float, sign: float) -> tuple[np.ndarray, np.ndarray]:
    """Free room next to the driven path at every point ahead, and how far ahead that is."""
    ahead = self.points[self.points[:, 0] < lookahead]
    return ahead[:, 0], sign * (ahead[:, 1] - np.interp(ahead[:, 0], model_path.x, model_path.y))


def steady_room(room: np.ndarray) -> float | None:
  """The room that a side of the road offers all the way, or None if there is no steady edge."""
  if len(room) < MIN_POINTS:
    return None
  tight, middle = np.percentile(room, (TIGHT_SHARE, 50))
  return float(tight) if middle - tight < MAX_SPREAD else None


def narrowest_room(x: np.ndarray, room: np.ndarray) -> float | None:
  """The room at the narrowest stretch, such as next to a parked car. A few stray points don't make one."""
  if len(room) < MIN_POINTS:
    return None
  stretches = [room[(x >= start) & (x < start + STRETCH)] for start in np.arange(NEAR_DISTANCE, LOOKAHEAD_RANGE[1], 0.5 * STRETCH)]
  return min((float(np.median(stretch)) for stretch in stretches if len(stretch) >= NARROW_POINTS), default=None)


class KeepRight:
  def __init__(self, dt: float) -> None:
    self.dt = dt
    self.reset()

  def reset(self) -> None:
    self.left, self.right = RoadSide(), RoadSide()
    self.scan_age = MAX_SCAN_AGE
    self.lead = NearestLead()
    self.road_width = 0.0
    self.left_unseen_for = LEFT_MEMORY
    self.narrowest: float | None = None
    self.narrowest_left: float | None = None
    self.free_edge: float | None = None     # remembered free right edge beside the car
    self.free_edge_left: float | None = None  # left room when it was last carried along
    self.free_edge_age = EDGE_MEMORY
    self.parked_ahead: float | None = None  # room next to a parked car ahead
    self.parked_seen_ago = PARKED_HOLD
    self.parked_clearance = MIN_EDGE_DISTANCE
    self.making_room = False
    self.moving = False
    self.since_move = UNDO_TIME
    self.since_undo = PAUSE_TIME
    self.undoing = False
    self.undoing_for = 0.0
    self.wanted_for = 0.0
    self.target_accel = 0.0
    self.lat_accel = 0.0
    self.since_model = 0.0

  @property
  def active(self) -> bool:
    return self.moving or self.undoing

  def add_scan(self, distances, left, right, age: float, v_ego: float, curvature: float) -> None:
    """A new look at the road, taken age seconds ago."""
    x = np.asarray(distances, dtype=float)
    x = np.where(x < self.lead.distance - LEAD_MARGIN, x, np.nan)
    self.left.add(x, np.asarray(left, dtype=float), age, v_ego, curvature)
    self.right.add(x, np.asarray(right, dtype=float), age, v_ego, curvature)
    self.scan_age = age

  def update(self, model, model_updated: bool, model_curvature: float, measured_curvature: float, v_ego: float, allowed: bool) -> float:
    """Returns the curvature to steer. Every curvature uses the sign of the model's desiredCurvature, positive to the right."""
    if not allowed or not MIN_SPEED < v_ego < MAX_SPEED or abs(model_curvature) > MAX_CURVATURE:
      self.reset()
      return model_curvature

    self.scan_age += self.dt
    self.since_model += self.dt
    for side in (self.left, self.right):
      side.advance(v_ego * self.dt, measured_curvature, self.dt)
    if model_updated:
      self.lead.update(model, self.since_model)
      self.target_accel = self._target_accel(*self._measure(model, v_ego, self.since_model), v_ego, self.since_model)
      self.since_model = 0.0
    smooth = PARKED_SMOOTH_TIME if self.making_room else SMOOTH_TIME
    self.lat_accel += self.dt / smooth * (self.target_accel - self.lat_accel)
    return model_curvature + self.lat_accel / max(v_ego, MIN_AUTHORITY_SPEED) ** 2

  def _measure(self, model, v_ego: float, dt: float) -> tuple[float | None, float | None]:
    """Free room to the left and right of the path. None if it isn't seen well enough or keeping right makes no sense."""
    lookahead = float(np.clip(LOOKAHEAD_TIME * v_ego, *LOOKAHEAD_RANGE))
    self.narrowest = self.narrowest_left = None
    complete = len(model.position.x) > 0 and len(model.laneLineProbs) == 4 and len(model.roadEdges) == 2
    if self.scan_age > MAX_SCAN_AGE or not complete or max(model.laneLineProbs) > CLEAR_LINE_PROB:
      return None, None
    left = steady_room(self.left.room(model.position, lookahead, -1.0)[1])
    right = steady_room(self.right.room(model.position, lookahead, 1.0)[1])
    # Look for parked cars as far ahead as possible.
    self.narrowest_left = narrowest_room(*self.left.room(model.position, LOOKAHEAD_RANGE[1], -1.0))
    right_x, right_room = self.right.room(model.position, LOOKAHEAD_RANGE[1], 1.0)
    self.narrowest = narrowest_room(right_x, right_room)
    self._track_parked(right_x, right_room, left, dt)
    if right is not None and self.narrowest is not None:
      right = min(right, self.narrowest + NARROW_ALLOWANCE)
      edge = model.roadEdges[1]
      if model.roadEdgeStds[1] < MAX_EDGE_STD:
        x = 0.5 * lookahead
        edge_room = float(np.interp(x, edge.x, edge.y) - np.interp(x, model.position.x, model.position.y))
        right = min(right, edge_room + EDGE_ALLOWANCE)
    self.left_unseen_for = 0.0 if left is not None else self.left_unseen_for + dt
    self.road_width -= WIDTH_LOSS_RATE * dt
    if left is not None and right is not None:
      if left + right > MAX_ROAD_WIDTH:
        self.narrowest = None
        return None, None
      self.road_width = max(self.road_width, left + right)
    return left, right

  def _track_parked(self, right_x: np.ndarray, right_room: np.ndarray, left: float | None, dt: float) -> None:
    """Whether a parked car narrows the right side ahead or beside the car."""
    parked = parked_step(right_x, right_room)
    near = right_room[right_x < NEAR_RANGE]
    beside = float(np.percentile(near, TIGHT_SHARE)) if len(near) >= PARKED_POINTS else None
    if parked is None and self.parked_ahead is not None and beside is not None and self.free_edge is not None and        beside < self.free_edge - PARKED_DROP:
      # The parked car is beside the car now, where there is no free edge before it to make a step.
      parked = beside
    if parked is None and beside is not None and (self.parked_ahead is None or beside > self.free_edge - 0.5 * PARKED_DROP if self.free_edge is not None else True):
      self.free_edge = beside
    if parked is not None:
      self.parked_ahead, self.parked_seen_ago = parked, 0.0
    else:
      self.parked_seen_ago += dt
      if self.parked_seen_ago >= PARKED_HOLD:
        self.parked_ahead = None

  def _target_accel(self, left: float | None, right: float | None, v_ego: float, dt: float) -> float:
    self.since_move += dt
    self.since_undo += dt
    self.making_room = False
    # A parked car ahead, seen early: make room smoothly, and only as far as the left side allows.
    if self.parked_ahead is not None and self.since_move < UNDO_TIME and self.narrowest_left is not None and        self.narrowest_left > self.parked_ahead + NARROW_ALLOWANCE:
      room = self.parked_ahead if self.narrowest is None else min(self.parked_ahead, self.narrowest)
      if room < PARKED_CLEARANCE:
        self.moving, self.wanted_for = False, 0.0
        self.making_room = True
        return max(PARKED_GAIN * (room - PARKED_CLEARANCE), -MAX_PARKED_LAT_ACCEL)

    # Original undo: a parked car or a narrower road leaves less than MIN_EDGE_DISTANCE on the right.
    self.undoing = self.since_move < UNDO_TIME and self.narrowest_left is not None and self.narrowest is not None and                    self.narrowest < MIN_EDGE_DISTANCE and self.narrowest_left > self.narrowest + NARROW_ALLOWANCE
    self.undoing_for = self.undoing_for + dt if self.undoing else 0.0
    if self.undoing and self.narrowest is not None:
      self.moving, self.wanted_for = False, 0.0
      if self.undoing_for >= MIN_UNDO_TIME:
        self.since_undo = 0.0
      return max(UNDO_GAIN * (self.narrowest - MIN_EDGE_DISTANCE), -MAX_UNDO_LAT_ACCEL)

    error = None
    if right is not None and self.left_unseen_for <= LEFT_MEMORY and self.road_width >= MIN_ROAD_WIDTH:
      target = target_edge_distance(self.road_width, v_ego)
      error = right - target
    if error is not None and error <= STOP_ERROR:
      self.moving, self.wanted_for = False, 0.0
      return 0.0
    # Edges come and go between frames, so forget slowly. The car is only steered while they are seen.
    wanted = error is not None and self.since_undo >= PAUSE_TIME and error > (STOP_ERROR if self.moving else START_ERROR)
    self.wanted_for = float(np.clip(self.wanted_for + (dt if wanted else -dt), 0.0, CONFIRM_TIME))
    self.moving = self.wanted_for > 0.0 if self.moving else self.wanted_for >= CONFIRM_TIME
    if not self.moving or error is None:
      return 0.0
    self.since_move = 0.0
    return min(GAIN * error, MAX_LAT_ACCEL)
