"""Moves to the right-hand side on a road without lane markings.

The driving model has no opinion about where to be on such a road. On recorded unmarked streets, started 1.5 m too far
to the left, it plans to come back by 0.2 m within 8 s. This measures the free road from kerb to kerb, or to the parked
cars, and nudges the car over until it is where human drivers keep, then leaves the steering to the model again.

It moves slowly, and only while both sides of the road are clearly seen. At junctions and in open areas one side opens
up, and on a narrow road there is no right-hand side to move to, so it does nothing there. It moves to the left only to
undo its own move, when a parked car or a narrower road ahead leaves too little room on the right.
"""
import numpy as np

CLEAR_LINE_PROB = 0.5
MIN_SPEED = 3.0          # m/s
MAX_SPEED = 17.0         # m/s, the edges are seen up to 36 m ahead, too short to make room for a parked car above this
MAX_CURVATURE = 0.02     # 1/m, tighter is a junction or a roundabout

SCAN_MEMORY = 1.5        # s
MAX_SCAN_AGE = 1.0       # s
NEAR_DISTANCE = 3.0      # m
LOOKAHEAD_TIME = 4.0     # s
LOOKAHEAD_RANGE = (14.0, 36.0)  # m
MIN_POINTS = 10
MAX_SPREAD = 1.2         # m, no steady edge, e.g. a side street or open ground
TIGHT_SHARE = 20         # percent, stay clear of the narrow places ahead rather than weaving between parked cars

MIN_ROAD_WIDTH = 5.5     # m, two cars can't comfortably pass each other below this
MAX_ROAD_WIDTH = 14.0    # m
# From the car's center to the right edge. Human drivers keep 2.2 m on a 6 m road, 2.7 m at 7 m and 3.0 m at 8 m.
EDGE_DISTANCE = (0.25, 0.6)     # share of the road width, plus m
EDGE_DISTANCE_RANGE = (1.9, 2.8)
START_ERROR = 0.35       # m
STOP_ERROR = 0.10        # m
CONFIRM_TIME = 1.0       # s
WIDTH_LOSS_RATE = 0.4    # m/s, an oncoming car hides part of the road for a moment, but the road is still there
LEFT_MEMORY = 3.0        # s

MIN_EDGE_DISTANCE = 1.9  # m, 0.9 m beside the car
NARROW_POINTS = 4        # measurements that agree on it
MIN_LEFT_DISTANCE = 2.2  # m
UNDO_TIME = 20.0         # s after moving over
PAUSE_TIME = 10.0        # s after making room for a parked car, there may be more of them

GAIN = 0.4               # 1/s^2
MAX_LAT_ACCEL = 0.3      # m/s^2
UNDO_GAIN = 2.0
MAX_UNDO_LAT_ACCEL = 0.7
MIN_AUTHORITY_SPEED = 5.0  # m/s, the curvature limit stops growing below this
SMOOTH_TIME = 0.5        # s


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
    seen = np.isfinite(y)
    scan = RoadSide()
    scan.points = np.column_stack((x[seen], y[seen], np.zeros(seen.sum())))
    scan.advance(v_ego * age, curvature, age)
    self.points = np.vstack((self.points, scan.points))

  def room(self, model_path, lookahead: float, sign: float) -> np.ndarray:
    """Free room next to the driven path at every point ahead, narrowest first."""
    ahead = self.points[self.points[:, 0] < lookahead]
    return np.sort(sign * (ahead[:, 1] - np.interp(ahead[:, 0], model_path.x, model_path.y)))


def steady_room(room: np.ndarray) -> float | None:
  """The room that a side of the road offers all the way, or None if there is no steady edge."""
  if len(room) < MIN_POINTS:
    return None
  tight, middle = np.percentile(room, (TIGHT_SHARE, 50))
  return float(tight) if middle - tight < MAX_SPREAD else None


class KeepRight:
  def __init__(self, dt: float) -> None:
    self.dt = dt
    self.reset()

  def reset(self) -> None:
    self.left, self.right = RoadSide(), RoadSide()
    self.scan_age = MAX_SCAN_AGE
    self.road_width = 0.0
    self.left_unseen_for = LEFT_MEMORY
    self.narrowest: float | None = None
    self.moving = False
    self.since_move = UNDO_TIME
    self.since_undo = PAUSE_TIME
    self.undoing = False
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
      self.target_accel = self._target_accel(*self._measure(model, v_ego, self.since_model), self.since_model)
      self.since_model = 0.0
    self.lat_accel += self.dt / SMOOTH_TIME * (self.target_accel - self.lat_accel)
    return model_curvature + self.lat_accel / max(v_ego, MIN_AUTHORITY_SPEED) ** 2

  def _measure(self, model, v_ego: float, dt: float) -> tuple[float | None, float | None]:
    """Free room to the left and right of the path. None if it isn't seen well enough or keeping right makes no sense."""
    lookahead = float(np.clip(LOOKAHEAD_TIME * v_ego, *LOOKAHEAD_RANGE))
    self.narrowest = None
    if self.scan_age > MAX_SCAN_AGE or not len(model.position.x) or len(model.laneLineProbs) != 4 or max(model.laneLineProbs) > CLEAR_LINE_PROB:
      return None, None
    left = steady_room(self.left.room(model.position, lookahead, -1.0))
    room = self.right.room(model.position, lookahead, 1.0)
    right = steady_room(room)
    self.narrowest = float(room[NARROW_POINTS - 1]) if len(room) >= MIN_POINTS else None
    self.left_unseen_for = 0.0 if left is not None else self.left_unseen_for + dt
    self.road_width -= WIDTH_LOSS_RATE * dt
    if left is not None and right is not None:
      if left + right > MAX_ROAD_WIDTH:
        self.narrowest = None
        return None, None
      self.road_width = max(self.road_width, left + right)
    return left, right

  def _target_accel(self, left: float | None, right: float | None, dt: float) -> float:
    self.since_move += dt
    self.since_undo += dt
    self.undoing = self.since_move < UNDO_TIME and left is not None and left > MIN_LEFT_DISTANCE and \
                   self.narrowest is not None and self.narrowest < MIN_EDGE_DISTANCE
    if self.undoing:
      self.moving, self.wanted_for, self.since_undo = False, 0.0, 0.0
      return max(UNDO_GAIN * (self.narrowest - MIN_EDGE_DISTANCE), -MAX_UNDO_LAT_ACCEL)

    error = None
    if right is not None and self.left_unseen_for <= LEFT_MEMORY and self.road_width >= MIN_ROAD_WIDTH:
      share, extra = EDGE_DISTANCE
      error = right - float(np.clip(share * self.road_width + extra, *EDGE_DISTANCE_RANGE))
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
