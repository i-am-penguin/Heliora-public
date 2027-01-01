"""Moves over inside the lane for a stopped car, a cone or debris that is partly in it.

It only asks for a sideways offset. LateralBufferController checks the lane lines, the road edges and the blind spots
before using it, and braking for the car ahead does not depend on it.

The margins follow Autoware's static obstacle avoidance: a hard margin that is always kept, and a soft margin that
shrinks when the lane is too narrow for it.
"""
import numpy as np

MIN_SPEED = 8.0         # m/s
MAX_STOPPED_SPEED = 2.0 # m/s
MIN_LEAD_PROB = 0.5
MAX_DISTANCE = 120.0    # m
CONFIRM_TIME = 0.25     # s
LOST_TIME = 1.0         # s
LOST_DISTANCE = 25.0    # m, closer than this the model often drops a car at the edge of the lane
PASSED_DISTANCE = -7.0  # m, the car is behind the rear bumper
SIDE_FILTER_TIME = 0.3  # s

HALF_WIDTH = 0.99       # m, this car
HALF_CAR_WIDTHS = HALF_WIDTH + 0.95  # m, this car and the stopped one
HARD_MARGIN = 0.2       # m
SOFT_MARGIN = 0.3       # m
MAX_REQUEST = 0.5       # m


class InLanePass:
  def __init__(self) -> None:
    self.reset()

  def reset(self) -> None:
    self.distance: float | None = None
    self.side = 0.0  # m from the lane center to the stopped car, + = left
    self.half_widths = HALF_CAR_WIDTHS
    self.seen_time = 0.0
    self.unseen_time = 0.0

  def update(self, leads, left_line, right_line, v_ego: float, dt: float, obstacles=()) -> float | None:
    """
    Returns the offset to ask for in meters, + = left, or None. The leads and lane lines use the model's y, + = right.

    The stopped car is measured from the middle between the lane lines. Both come from the same image, so this also
    works in curves and while the car is moving over. The model's path wanders too much for it.

    obstacles come from RoadObstacles.to_pass(): distance, side from the lane center (+ = left) and half the width.
    """
    if v_ego < MIN_SPEED and self.distance is None:
      return None

    if self.distance is not None:
      self.distance -= v_ego * dt
    stopped = self._nearest_stopped(leads, left_line, right_line)
    half_widths = HALF_CAR_WIDTHS
    for distance, side, half_width in obstacles:
      if distance < MAX_DISTANCE and (stopped is None or distance < stopped[0]):
        stopped, half_widths = (distance, side), HALF_WIDTH + half_width
    if stopped is not None:
      distance, side = stopped
      if self.distance is None or side * self.side < 0.0:
        self.reset()
        self.side = side
      self.side += min(1.0, dt / SIDE_FILTER_TIME) * (side - self.side)
      self.distance, self.half_widths = distance, half_widths
      self.seen_time += dt
      self.unseen_time = 0.0
    elif self.distance is not None:
      self.unseen_time += dt
      confirmed = self.seen_time >= CONFIRM_TIME
      if self.distance < PASSED_DISTANCE or (self.unseen_time > LOST_TIME and (not confirmed or self.distance > LOST_DISTANCE)):
        self.reset()

    if self.distance is None or self.seen_time < CONFIRM_TIME:
      return None
    room = abs(self.side) - self.half_widths
    if room + MAX_REQUEST < HARD_MARGIN:
      return None  # no way past inside the lane, so stay in the middle and brake
    needed = HARD_MARGIN + SOFT_MARGIN - room
    if needed <= 0.0:
      return None
    return float(-np.sign(self.side) * min(needed, MAX_REQUEST))

  @staticmethod
  def _nearest_stopped(leads, left_line, right_line) -> tuple[float, float] | None:
    nearest = None
    for lead in leads:
      if lead.prob < MIN_LEAD_PROB or not len(lead.x) or not len(lead.y) or not len(lead.v) or not len(left_line.x) or not len(right_line.x):
        continue
      distance = float(lead.x[0])
      if lead.v[0] > MAX_STOPPED_SPEED or not 0.0 < distance < MAX_DISTANCE or (nearest is not None and distance >= nearest[0]):
        continue
      center = 0.5 * (np.interp(distance, left_line.x, left_line.y) + np.interp(distance, right_line.x, right_line.y))
      nearest = distance, float(center) - float(lead.y[0])
    return nearest
