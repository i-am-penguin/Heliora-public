"""Keeps a steady position in the road when the lane lines are faded or missing.

The driving model already steers without lane lines, but with nothing to measure against it can wander. This compares
the model's path with two references: a well seen road edge, and the trail of the car ahead. Each reference has an
offset to the lane center. The offset is learned while the lane lines are clear and slowly follows the model's path once
they fade, so the correction damps a wander but can never hold the car against a lasting change of the model's mind.

The limits come from recorded drives, comparing each reference with clear lane lines after 5 s: a lead car's trail is
within 0.41 m in 90% of frames and a road edge within 0.45 m if its std is below 0.3 m, but 0.76 m or more above that.
"""
import numpy as np

CLEAR_LANE_PROB = 0.5
MIN_SPEED = 5.0          # m/s
MAX_CURVATURE = 0.02     # 1/m, tighter is a junction or a roundabout, where edges and cars ahead lead elsewhere

LOOKAHEAD_TIME = 0.8     # s
LOOKAHEAD_RANGE = (10.0, 25.0)  # m
MAX_EDGE_STD = 0.3       # m
MAX_EDGE_DISTANCE = 6.0  # m
MIN_LEAD_PROB = 0.7
MAX_LEAD_DISTANCE = 80.0 # m
MAX_LEAD_JUMP = 4.0      # m between model frames, a different car
MAX_TRAIL_LENGTH = 150.0 # m
TRAIL_WINDOW = 4.0       # m
NEAR_DISTANCE = 5.0      # m, where the car is now

LEARN_TIME = 1.0         # s, while the lines are clear
FOLLOW_TIME = 10.0       # s, once they are faded
MAX_ERROR = 1.0          # m, the reference went somewhere else, e.g. a lay-by, a slip road or a lead changing lane
REJECT_TIME = 3.0        # s
MAX_LEAD_DEPARTURE = 1.1 # m sideways between its trail and the car itself, it is changing lane or turning off
MAX_DISAGREEMENT = 0.6   # m between references

DEADBAND = 0.15          # m
GAIN = 1.0               # 1/s^2
MAX_LAT_ACCEL = 0.5      # m/s^2
MIN_AUTHORITY_SPEED = 10.0  # m/s, the curvature limit stops growing below this
SMOOTH_TIME = 0.4        # s


class Reference:
  """Something that runs along the lane at a steady offset."""
  def __init__(self) -> None:
    self.offset: float | None = None
    self.rejected_for = 0.0

  def reject(self) -> None:
    self.offset = None
    self.rejected_for = REJECT_TIME

  def error(self, position: float | None, near: float | None, path: float, lane_center: float | None, dt: float) -> float | None:
    """How far the lane center lies to the right, according to this reference.

    The model's path and the car both have to be off to the same side. Otherwise the correction would carry the car past
    the lane center while the model is already steering back.
    """
    self.rejected_for = max(0.0, self.rejected_for - dt)
    if position is None or near is None or self.rejected_for > 0.0:
      self.offset = None
      return None

    target = position - (path if lane_center is None else lane_center)
    if self.offset is None:
      self.offset = target
    elif abs(target - self.offset) > MAX_ERROR:
      self.reject()
      return None
    self.offset += dt / (FOLLOW_TIME if lane_center is None else LEARN_TIME) * (target - self.offset)
    path_error = position - self.offset - path
    car_error = near - self.offset
    return 0.0 if path_error * car_error <= 0.0 else min(path_error, car_error, key=abs)


class LeadTrail:
  """Where the car ahead has driven, moved along with our own car."""
  def __init__(self) -> None:
    self.reset()

  def reset(self) -> None:
    self.points = np.zeros((0, 2))  # x forward, y right
    self.last: tuple[float, float] | None = None

  def advance(self, distance: float, curvature: float) -> None:
    if len(self.points):
      turn = curvature * distance
      x, y = self.points[:, 0] - distance, self.points[:, 1]
      self.points = np.column_stack((x + turn * y, y - turn * x))

  def add(self, leads) -> None:
    if not len(leads) or leads[0].prob < MIN_LEAD_PROB or not 0.0 < leads[0].x[0] < MAX_LEAD_DISTANCE:
      self.reset()
      return
    x, y = float(leads[0].x[0]), float(leads[0].y[0])
    if self.last is not None and abs(x - self.last[0]) + 2.0 * abs(y - self.last[1]) > MAX_LEAD_JUMP:
      self.reset()
    self.last = (x, y)
    keep = self.points[:, 0] > x - MAX_TRAIL_LENGTH
    self.points = np.vstack((self.points[keep], (x, y)))

  def position_at(self, distance: float) -> float | None:
    if not len(self.points) or not self.points[:, 0].min() < distance < self.points[:, 0].max():
      return None
    near = np.abs(self.points[:, 0] - distance) < TRAIL_WINDOW
    return float(np.mean(self.points[near, 1])) if near.any() else None


class FadedLines:
  def __init__(self, dt: float) -> None:
    self.dt = dt
    self.trail = LeadTrail()
    self.reset()

  def reset(self) -> None:
    self.trail.reset()
    self.edges = (Reference(), Reference())
    self.lead = Reference()
    self.target_accel = 0.0
    self.lat_accel = 0.0
    self.since_model = 0.0

  def update(self, model, model_updated: bool, model_curvature: float, measured_curvature: float, v_ego: float, allowed: bool) -> float:
    """Returns the curvature to steer. Every curvature uses the sign of the model's desiredCurvature, positive to the right."""
    if not allowed or v_ego < MIN_SPEED or abs(model_curvature) > MAX_CURVATURE:
      self.reset()
      return model_curvature

    self.trail.advance(v_ego * self.dt, measured_curvature)
    self.since_model += self.dt
    if model_updated:
      self.target_accel = self._target_accel(model, v_ego, self.since_model)
      self.since_model = 0.0
    self.lat_accel += self.dt / SMOOTH_TIME * (self.target_accel - self.lat_accel)
    return model_curvature + self.lat_accel / max(v_ego, MIN_AUTHORITY_SPEED) ** 2

  def _target_accel(self, model, v_ego: float, dt: float) -> float:
    self.trail.add(model.leadsV3)
    distance = float(np.clip(LOOKAHEAD_TIME * v_ego, *LOOKAHEAD_RANGE))
    if not len(model.position.x) or model.position.x[-1] < distance or len(model.laneLines) != 4 or len(model.roadEdges) != 2:
      return 0.0

    def path_at(x: float) -> float:
      return float(np.interp(x, model.position.x, model.position.y))

    path = path_at(distance)
    left, right = (float(np.interp(distance, line.x, line.y)) for line in (model.laneLines[1], model.laneLines[2]))
    lines_clear = min(model.laneLineProbs[1], model.laneLineProbs[2]) >= CLEAR_LANE_PROB
    lane_center = 0.5 * (left + right) if lines_clear else None

    trail = self.trail.position_at(distance)
    if trail is not None and self.trail.last is not None and self.trail.last[0] < model.position.x[-1]:
      # A wander of the model moves its path away from the trail and the lead alike, a lane change of the lead does not
      lead_x, lead_y = self.trail.last
      if abs((lead_y - path_at(lead_x)) - (trail - path)) > MAX_LEAD_DEPARTURE:
        self.trail.reset()
        self.lead.reject()
        trail = None

    errors = [self.lead.error(trail, self.trail.position_at(NEAR_DISTANCE), path, lane_center, dt)]
    for reference, edge, std in zip(self.edges, model.roadEdges, model.roadEdgeStds, strict=True):
      position = float(np.interp(distance, edge.x, edge.y))
      seen = std < MAX_EDGE_STD and abs(position - path) < MAX_EDGE_DISTANCE
      errors.append(reference.error(position if seen else None, float(np.interp(NEAR_DISTANCE, edge.x, edge.y)), path, lane_center, dt))

    # One clear line is enough for the model to hold its position
    if max(model.laneLineProbs[1], model.laneLineProbs[2]) >= CLEAR_LANE_PROB:
      return 0.0
    found = [e for e in errors if e is not None]
    if not found or max(found) - min(found) > MAX_DISAGREEMENT:
      return 0.0
    error = float(np.mean(found))
    return float(np.clip(GAIN * np.sign(error) * max(0.0, abs(error) - DEADBAND), -MAX_LAT_ACCEL, MAX_LAT_ACCEL))
