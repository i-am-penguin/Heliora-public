"""Wait for vehicles that cross our way at turns and junctions, and leave the decision to go to the driver.

Works from helioraObjectTracks, so it only acts while the object detector option is on. It follows each vehicle on the
road instead of in the picture, because the detector's own tracks belong to one view each and break when a car moves by
more than half its length between two looks. Then it checks whether the vehicle and our planned path meet at about the
same time, and if so stops the car before the place where they meet.

Seeing a car proves that the way is taken. Seeing none proves nothing: from the line, the wide camera covers the nearest
lane for about 8 m to the side, which a car at 50 km/h drives in 0.6 s. So once the car stands at a turn without a
traffic light, or has stopped for crossing traffic, it stays there until the driver taps the accelerator. This can only lower the
planner's acceleration.
"""
from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field

import numpy as np

from openpilot.common.realtime import DT_MDL
from openpilot.selfdrive.controls.radard import RADAR_TO_CAMERA

MIN_PROB = 0.55  # same as the longitudinal safety overlay
CLASSES = ("vehicle", "cyclist")
HALF_LENGTH_M = {"vehicle": 2.3, "cyclist": 0.9}
HALF_WIDTH_M = {"vehicle": 0.95, "cyclist": 0.3}
OUR_HALF_WIDTH_M = 0.95
ROOM_M = 0.4  # between the two

# Following a vehicle on the road
HISTORY_T = 3.5  # s
MAX_GONE_T = 1.5  # s. Each view has its turn about once a second
MAX_V = 30.0  # m/s
TYPICAL_V = 10.0  # m/s, before it has been measured
GATE_SIGMAS = 3.0
TURNS_M = 1.0  # how far off a straight line a vehicle may get until the next look
LASTING = 0.5  # of the error: stays the same from look to look, so it doesn't look like movement
DRIFT = 0.17  # of our speed: how fast something parked seems to move towards us or away, because the error in distance changes as we get closer
SPOT_M = 0.5  # two looks at something parked are this close together, plus the expected error
SPOT_SIGMAS = 1.5
EDGE = {"wideRoad": 1.2, "road": 0.47}  # to the side per meter ahead. Further out, a part of the vehicle may be outside the picture
CUT_OFF_M = 2.0  # and its middle is off by up to this
PARKED_SHARE = 0.35  # of the looks that find something in the same spot. In flowing traffic a spot is empty most of the time

# What counts as crossing
MIN_LOOKS = 3
SURE_LOOKS = 3  # where we don't turn, so that nothing should be crossing
MIN_SEEN_T = 0.35  # s
MIN_V = 2.0  # m/s
MIN_SIGMAS = 2.5  # of its speed
MAX_V_ERROR = 4.0  # m/s
OURS_DEG = 40.0  # drives the way we drive: a lead, or traffic beside us
CROSSING_DEG = (50.0, 130.0)  # across a road that we follow
HEAD_ON_DEG = 160.0  # comes towards us beside our path rather than across it
MIN_ONCOMING_SIDE_M = 1.5
ONCOMING_DEG = 155.0  # from our road: drives on it, towards us
MIN_ONCOMING_SIGMAS = 1.0  # of its speed. Less sure than for the others, because we only wait for it where we turn left anyway
MIN_ONCOMING_V = 3.0  # m/s
ONCOMING_LOOKS = 2
MAX_ONCOMING_V = 20.0  # m/s, for what may be faster than measured
ONCOMING_V = 12.0  # m/s, what we expect of a vehicle on the other side of our road until its speed is measured
BEND_DEG = 5.0
SQUARE_DEG = 35.0  # roads mostly cross at right angles, so this much off that is taken for error
STRAIGHT_CURVATURE = 0.01  # 1/m, below this we still follow the road that we turn off
LOOK_AHEAD_T = 7.0  # s
BEFORE_T = 1.0  # s, still in the way if it leaves our path this long before we arrive
AFTER_T = 2.5  # s, or gets there this long after, because we need time to get out of its way
GO_ACCEL = 1.2  # m/s^2, how we would drive on
GO_V = 6.0  # m/s

# Stopping and waiting
STOP_BEFORE_M = 2.0  # from our bumper to where they pass
LANE_M = 3.65  # don't wait for the far lane in the middle of the near one
START_DECEL = 1.0  # m/s^2, below this there is time to wait and see
MAX_DECEL = 3.48  # the car's limit
TOO_LATE_DECEL = 9.0  # m/s^2
MIN_ROOM_M = 0.5
CLEAR_T = 1.5  # s without anybody before driving on
NEAR_STOP_M = 4.0  # closer to the stopping point than this the car finishes its stop
STANDS_V = 0.3  # m/s
TURN_V = 12.0  # m/s, faster than this an indicator means a lane change
MIN_TURN_DEG = 20.0  # of our path
LIGHT_M = 30.0  # a traffic light seen over this distance is still the one in charge
LEAD_M = 12.0  # behind a lead this close we wait in a queue, not at the junction
OVERRIDE_T = 8.0  # s after the driver pressed the accelerator
CAUSE_T = 3.0  # s between braking for a vehicle and standing because of it
MIN_PATH_M = 12.0


def _angle_deg(a: np.ndarray, b: np.ndarray) -> float:
  """Between two directions, 0 to 180."""
  return math.degrees(math.acos(float(np.clip(a @ b / max(np.linalg.norm(a) * np.linalg.norm(b), 1e-6), -1.0, 1.0))))


@dataclass(eq=False)
class _Vehicle:
  """Looks are time, position and its covariance, on a map that stands still while we drive."""
  cls: str
  looks: deque = field(default_factory=deque)
  drives_our_way: bool = False
  parked_row: bool = False  # several parked cars that the detector finds in turn look like one that moves

  def fit(self, here: np.ndarray, v_ego: float) -> None:
    """Position at the last look and velocity: the straight line through the looks, each as good as the detector says."""
    now = self.looks[-1][0]
    info, vec = np.diag([0.0, 0.0, TYPICAL_V ** -2, TYPICAL_V ** -2]), np.zeros(4)
    for t, p, cov in self.looks:
      h = np.array([[1.0, 0.0, t - now, 0.0], [0.0, 1.0, 0.0, t - now]])
      weight = h.T @ np.linalg.inv((1.0 - LASTING) * cov)
      info += weight @ h
      vec += weight @ p
    self.cov = np.linalg.inv(info)
    state = self.cov @ vec
    sight = (state[:2] - here) / max(float(np.linalg.norm(state[:2] - here)), 1e-3)
    self.unknown = self.cov[2:, 2:] / TYPICAL_V ** 2  # how much of the velocity is expectation: 1 before it has been measured
    self.cov[2:, 2:] += (DRIFT * v_ego) ** 2 * np.outer(sight, sight)
    self.position, self.velocity = state[:2], state[2:]
    self.position_cov = self.cov[:2, :2] + LASTING * self.looks[-1][2]

  def miss(self, t: float, p: np.ndarray, cov: np.ndarray) -> float:
    """How far a new position is from where this vehicle should be by now, in terms of the expected error."""
    past = t - self.looks[-1][0]
    if past <= 0.0:
      return math.inf  # it already has its place in this picture
    off = p - self.position - self.velocity * past
    if np.linalg.norm(p - self.position) > MAX_V * past + 3.0 * math.sqrt(np.trace(cov)):
      return math.inf
    spread = self.position_cov + cov + past ** 2 * self.cov[2:, 2:] + TURNS_M ** 2 * np.eye(2)
    return math.sqrt(off @ np.linalg.solve(spread, off))

  def speed_along(self, way: np.ndarray) -> tuple[float, float]:
    """And its expected error."""
    return float(self.velocity @ way), math.sqrt(way @ self.cov[2:, 2:] @ way)

  @property
  def seen_enough(self) -> bool:
    return len(self.looks) >= MIN_LOOKS and self.looks[-1][0] - self.looks[0][0] >= MIN_SEEN_T

  @property
  def sure(self) -> bool:
    """Whether it has been seen moving long enough to trust where it is going."""
    v, error = self.speed_along(self.velocity / max(float(np.linalg.norm(self.velocity)), 1e-3))
    return self.seen_enough and v > max(MIN_V, MIN_SIGMAS * error) and error < MAX_V_ERROR


class CrossingTraffic:
  def __init__(self, dt: float = DT_MDL):
    self.dt = dt
    self.reset()

  def reset(self) -> None:
    self.t = 0.0
    self.poses: deque = deque(maxlen=round(1.0 / self.dt))  # time, x ahead, y right, heading right, since reset
    self.pose = (0.0, 0.0, 0.0)
    self.road = self.pose  # where we last drove straight on: the road that we turn off
    self.vehicles: list[_Vehicle] = []
    self.raw: dict[int, tuple[float, float]] = {}
    self.looks: deque = deque()  # time, and where each vehicle was
    self.path: np.ndarray | None = None  # on the same map
    self.stop: np.ndarray | None = None  # where to stand
    self.stop_s = math.inf  # m until there
    self.seen_t = self.braked_t = self.released_t = -math.inf
    self.holding = False
    self.tracks_t = -math.inf
    self.travelled, self.light_at = 0.0, -math.inf

  @property
  def advisory(self) -> str:
    if self.holding:
      return "Crossing traffic: tap the accelerator when the way is clear"
    return "Waiting for crossing traffic" if self.stop is not None else ""

  @property
  def coming(self) -> bool:
    """Whether somebody is about to cross our path. False doesn't mean that the way is clear: the camera can't see far enough to the sides."""
    return self.t - self.seen_t < CLEAR_T

  # Where things are

  def _move(self, v_ego: float, yaw_rate: float) -> None:
    self.t += self.dt
    self.travelled += v_ego * self.dt
    x, y, heading = self.pose
    middle = heading + 0.5 * yaw_rate * self.dt
    self.pose = (x + v_ego * self.dt * math.cos(middle), y + v_ego * self.dt * math.sin(middle), heading + yaw_rate * self.dt)
    self.poses.append((self.t, *self.pose))
    if v_ego > 1.0 and abs(yaw_rate) < STRAIGHT_CURVATURE * v_ego:
      self.road = self.pose

  def _to_map(self, points: np.ndarray, pose: tuple[float, float, float]) -> np.ndarray:
    """From ahead and right of the camera."""
    c, s = math.cos(pose[2]), math.sin(pose[2])
    return points @ np.array([[c, s], [-s, c]]) + np.array(pose[:2])

  def _look(self, object_tracks, age: float, v_ego: float) -> None:
    """Match what the detector has found since the last cycle with the vehicles that we know, nearest first."""
    tracks = object_tracks.tracks if object_tracks is not None and object_tracks.available else []
    taken = min(self.poses, key=lambda p: abs(p[0] - (self.t - age)))
    raw, new = {}, []
    for tr in tracks:
      raw[tr.trackId] = (tr.dRel, tr.yRel)
      cls = str(getattr(tr, "class"))
      if cls not in CLASSES or tr.prob < MIN_PROB or tr.occluded or tr.dRel <= 0.4 or raw[tr.trackId] == self.raw.get(tr.trackId):
        continue  # an unchanged track is only repeated, while another view has its turn
      bearing = -tr.yRel / tr.dRel
      # The error in distance moves it along the line of sight, the other one across
      side = 0.25 + 0.005 * tr.dRel
      if abs(bearing) > EDGE.get(str(tr.sourceCamera), EDGE["wideRoad"]):
        side += CUT_OFF_M
      line, across = np.array([1.0, bearing]), np.array([0.0, 1.0])
      cov = max(tr.dRelStd, 0.05 * tr.dRel, 0.3) ** 2 * np.outer(line, line) + side ** 2 * np.outer(across, across) + 0.01 * np.eye(2)
      turn = self._to_map(np.eye(2), (0.0, 0.0, taken[3]))
      new.append((cls, self._to_map(np.array([tr.dRel, -tr.yRel]), taken[1:]), turn.T @ cov @ turn))
    self.raw = raw

    pairs = sorted(((v.miss(taken[0], p, cov), i, j) for i, v in enumerate(self.vehicles) for j, (cls, p, cov) in enumerate(new) if cls == v.cls),
                   key=lambda x: x[0])
    old, used = set(), set()
    owners: dict[int, _Vehicle] = {}
    for miss, i, j in pairs:
      if miss > GATE_SIGMAS:
        break
      if i in old or j in used:
        continue
      old.add(i)
      used.add(j)
      owners[j] = self.vehicles[i]
      self.vehicles[i].looks.append((taken[0], *new[j][1:]))
    for j, (cls, p, cov) in enumerate(new):
      if j not in used:
        owners[j] = _Vehicle(cls, deque([(taken[0], p, cov)]))
        self.vehicles.append(owners[j])
    if new:
      self.looks.append((taken[0], [(p, owners[j]) for j, (_, p, _) in enumerate(new)]))
    while self.looks and self.t - self.looks[0][0] > HISTORY_T:
      self.looks.popleft()
    for v in self.vehicles:
      while self.t - v.looks[0][0] > HISTORY_T and len(v.looks) > 1:
        v.looks.popleft()
      if v.looks[-1][0] == taken[0]:
        v.fit(np.array(taken[1:3]), v_ego)
        v.parked_row = len(v.looks) >= MIN_LOOKS and self._parked_row(v)
    self.vehicles = [v for v in self.vehicles if self.t - v.looks[-1][0] < MAX_GONE_T]

  def _parked_row(self, v: _Vehicle) -> bool:
    """Whether the places that it seems to have passed through are taken by others most of the time."""
    times = np.array([t for t, _ in self.looks])
    places = np.array([p for _, found in self.looks for p, _ in found])
    others = np.array([owner is not v for _, found in self.looks for _, owner in found])
    starts = np.cumsum([0] + [len(found) for _, found in self.looks])[:-1]
    shares = []
    for t, p, cov in v.looks:
      off = places - p
      close = others & (np.einsum("ij,jk,ik->i", off, np.linalg.inv(cov + SPOT_M ** 2 * np.eye(2)), off) < SPOT_SIGMAS ** 2)
      there = np.logical_or.reduceat(close, starts)
      first = times[np.argmax(there)] if there.any() else t
      since = there[(times >= first) & (times != t)]
      shares.append(float(np.mean(since)) if len(since) > 1 else 0.0)
    return float(np.median(shares)) > PARKED_SHARE

  def _follow_path(self, path_x, path_y) -> None:
    """Keep the last good path: the driving model plans no way through the turn while the car waits."""
    if len(path_x) > 1 and len(path_x) == len(path_y):
      path = np.column_stack([path_x, path_y]).astype(float)
      if np.isfinite(path).all() and np.linalg.norm(np.diff(path, axis=0), axis=1).sum() >= MIN_PATH_M and (self.stop is None or self.path is None):
        self.path = self._to_map(path, self.pose)

  def _path_ahead(self) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """Points every half meter from the camera on, how far away they are, and the direction there."""
    if self.path is None:
      return None
    steps = np.linalg.norm(np.diff(self.path, axis=0), axis=1)
    s = np.concatenate([[0.0], np.cumsum(steps)])
    fine = np.arange(0.0, min(s[-1], 80.0), 0.5)
    points = np.column_stack([np.interp(fine, s, self.path[:, i]) for i in range(2)])
    here = int(np.argmin(np.linalg.norm(points - np.array(self.pose[:2]), axis=1)))
    points = points[here:]
    if len(points) < 4:
      return None
    return points, fine[here:] - fine[here], np.gradient(points, axis=0)

  # Who is in the way

  def _meets(self, v: _Vehicle, points: np.ndarray, s: np.ndarray, direction: np.ndarray, v_ego: float, turn: str) -> float | None:
    """How far along our path somebody will be in the way at about the time that we get there."""
    road = np.array([math.cos(self.road[2]), math.sin(self.road[2])])
    right = np.array([-road[1], road[0]])
    to_us, error = v.speed_along(-road)
    across, across_error = v.speed_along(right)
    off = v.position - np.array(self.road[:2])
    if turn == "left" and len(v.looks) >= ONCOMING_LOOKS and road[0] * off[1] - road[1] * off[0] < -MIN_ONCOMING_SIDE_M:
      # Only a left turn leads across the other direction. We have to wait there anyway, so here it must prove that it stands still
      expected = to_us + ONCOMING_V * float(road @ v.unknown @ road)
      if expected > max(MIN_ONCOMING_V, MIN_ONCOMING_SIGMAS * error) and abs(across) < math.tan(math.radians(180.0 - ONCOMING_DEG)) * expected:
        # It keeps its lane: what it seems to move sideways is mostly error, and would put it in another one
        return self._meets_at(v, -road, (expected, max(expected, min(expected + error, MAX_ONCOMING_V))), points, s, direction, v_ego, turn)
    if not v.seen_enough or to_us > abs(across) / math.tan(math.radians(180.0 - ONCOMING_DEG)):
      return None
    if not turn and (len(v.looks) < SURE_LOOKS or abs(self.pose[2] - self.road[2]) > math.radians(BEND_DEG)):
      return None  # on a bend, everything beside the road seems to cross
    if abs(across) > max(MIN_V, MIN_SIGMAS * across_error) and abs(to_us) < math.tan(math.radians(SQUARE_DEG)) * abs(across):
      return self._meets_at(v, math.copysign(1.0, across) * right, (abs(across),), points, s, direction, v_ego, turn)
    if not turn or not v.sure:
      return None
    speed = float(np.linalg.norm(v.velocity))
    return self._meets_at(v, v.velocity / speed, (speed,), points, s, direction, v_ego, turn)

  def _meets_at(self, v: _Vehicle, way: np.ndarray, speeds: tuple[float, ...], points: np.ndarray, s: np.ndarray, direction: np.ndarray,
                v_ego: float, turn: str) -> float | None:
    speed = max(v_ego, GO_V)
    to_speed = (speed - v_ego) / GO_ACCEL
    arrive = np.where(s < (v_ego + speed) / 2.0 * to_speed, (np.sqrt(v_ego ** 2 + 2.0 * GO_ACCEL * s) - v_ego) / GO_ACCEL,
                      to_speed + (s - (v_ego + speed) / 2.0 * to_speed) / speed)
    heading = np.array([math.cos(self.pose[2]), math.sin(self.pose[2])])
    times = np.arange(0.0, LOOK_AHEAD_T, 0.2)
    half = HALF_LENGTH_M[v.cls] - HALF_WIDTH_M[v.cls]
    gap = times[None] - arrive[:, None]
    hit = np.zeros(gap.shape, bool)
    for its_speed in speeds:
      centers = v.position + way * its_speed * (times + self.t - v.looks[-1][0])[:, None]
      off = points[:, None] - centers[None]
      beyond = np.maximum(0.0, np.abs(off @ way) - half)
      sideways = off @ np.array([-way[1], way[0]])
      near = beyond ** 2 + sideways ** 2 < (HALF_WIDTH_M[v.cls] + OUR_HALF_WIDTH_M + ROOM_M) ** 2
      hit |= near & (gap > -BEFORE_T) & (gap < AFTER_T)
    if not hit.any():
      return None
    # Where we would meet, not only come close
    places = np.nonzero(hit.any(axis=1))[0]
    place = places[int(np.argmin(np.abs(sideways[places, 0])))]
    angle = _angle_deg(way, direction[place])
    if turn:
      if angle > HEAD_ON_DEG:
        return None
    elif not CROSSING_DEG[0] < angle < CROSSING_DEG[1] or not CROSSING_DEG[0] < _angle_deg(way, heading) < CROSSING_DEG[1]:
      return None  # on a road that bends, traffic in the other lane seems to cross
    where = float(s[places[0]])
    from_right = way[0] * direction[place][1] - way[1] * direction[place][0] > 0.0
    if from_right and angle < CROSSING_DEG[1]:
      where = max(0.0, where - LANE_M)
    return where

  def update(self, object_tracks, age: float, v_ego: float, yaw_rate: float, path_x, path_y, turn: str = "", light: bool = False,
             lead_m: float = math.inf, a_planned: float = 0.0, gas_pressed: bool = False, engaged: bool = True) -> tuple[float, bool]:
    """Returns the highest acceleration to allow, and whether to stay stopped.

    ``age``: seconds since the detector's picture was taken. ``path_x`` and ``path_y``: the driving model's path, y to the right.
    ``turn``: left or right, where the indicator or the route says that we turn. ``light``: a traffic light shows a color here.
    ``a_planned``: what the rest of the planner wants, to know whether the car stops for the crossing traffic or for something else.
    """
    self._move(v_ego, yaw_rate if math.isfinite(yaw_rate) else 0.0)
    self._look(object_tracks, age, v_ego)
    if object_tracks is not None and object_tracks.available:
      self.tracks_t = self.t
    if light:
      self.light_at = self.travelled
    light = self.travelled - self.light_at < LIGHT_M  # close to the line it is above the picture
    self._follow_path(path_x, path_y)
    heading = np.array([math.cos(self.pose[2]), math.sin(self.pose[2])])
    for v in self.vehicles:
      v.drives_our_way = v.drives_our_way or (v.sure and _angle_deg(v.velocity, heading) < OURS_DEG)

    if gas_pressed:
      self.released_t = self.t
    detecting = self.t - self.tracks_t < MAX_GONE_T or self.stop is not None or self.holding
    if not engaged or not detecting or self.t - self.released_t < OVERRIDE_T:
      self.stop, self.stop_s, self.holding, self.seen_t, self.braked_t = None, math.inf, False, -math.inf, -math.inf
      return math.inf, False

    ahead = self._path_ahead()
    turning, meet = False, None
    if ahead is not None:
      points, s, direction = ahead
      most = max(_angle_deg(direction[0], d) for d in direction[::4])
      turning = turn in ("left", "right") and v_ego < TURN_V and most > MIN_TURN_DEG
      others = [v for v in self.vehicles if not v.drives_our_way and not v.parked_row]
      found = [m for v in others if (m := self._meets(v, points, s, direction, v_ego, turn if turning else "")) is not None]
      if found:
        meet = min(found)
        room = meet - RADAR_TO_CAMERA - STOP_BEFORE_M
        # In a turn, stopping too late leaves us standing in their lane, so then the driver or the brakes for what is ahead decide.
        # On a straight road, slowing down still gives somebody who crosses the time to get through.
        need = v_ego ** 2 / (2.0 * max(room + STOP_BEFORE_M - MIN_ROOM_M, 0.1))
        if need < (MAX_DECEL if turning else TOO_LATE_DECEL) or v_ego < STANDS_V:
          self.seen_t = self.t
          at = points[int(np.argmin(np.abs(s - max(room, 0.0))))]
          if self.stop is None or room < self._to_stop() - 1.0:
            self.stop = at

    if self.stop is not None:
      self.stop_s = self._to_stop()
      if not self.coming and self.stop_s > NEAR_STOP_M and v_ego > STANDS_V:
        self.stop, self.stop_s = None, math.inf
    if self.stop is not None and v_ego ** 2 / (2.0 * max(self.stop_s, 0.1)) > 0.5 and a_planned > -0.5:
      self.braked_t = self.t

    if v_ego < STANDS_V and lead_m > LEAD_M:
      waited_for = self.stop is not None and self.t - self.braked_t < CAUSE_T
      # Green lets others turn left or come towards us as well, so there the driver decides too once we had to stop
      self.holding = self.holding or (waited_for and (not light or turn == "left")) or (turning and not light)
    elif v_ego > 2.0 * STANDS_V or lead_m <= LEAD_M:
      self.holding = False
    if self.holding:
      return -0.5, True
    if self.stop is None:
      return math.inf, False
    if v_ego < STANDS_V:  # a light is in charge, or a lead: go on by ourselves once nobody crosses any more
      if self.coming:
        return -0.5, True
      self.stop, self.stop_s = None, math.inf
      return math.inf, False
    need = v_ego ** 2 / (2.0 * max(self.stop_s, 0.3))
    if need < START_DECEL and self.stop_s > NEAR_STOP_M:
      # Roll on, but not faster than allows a gentle stop
      return max(0.0, 0.8 * (math.sqrt(2.0 * START_DECEL * self.stop_s) - v_ego)), False
    return -min(max(need, 0.5 if self.stop_s < 0.5 else 0.0), MAX_DECEL), False

  def _to_stop(self) -> float:
    if self.stop is None:
      return math.inf
    off = self.stop - np.array(self.pose[:2])
    ahead = off @ np.array([math.cos(self.pose[2]), math.sin(self.pose[2])])
    return float(np.linalg.norm(off)) if ahead > 0.0 else 0.0
