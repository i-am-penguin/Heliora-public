"""Planar geometry for routes, and route-relative map pose and progress tracking."""
import numpy as np

METERS_PER_DEGREE = 2 * np.pi * 6371008.8 / 360  # mean Earth radius, as Mapbox measures distances

# Training renders the map on the route rather than at the measured position:
# the ego is projected onto the route, the frame is centered there and headed along the route's tangent.
PROJECTION_WINDOW = (-30.0, 100.0)  # meters around the previous progress to search; a loop cannot capture the ego
HEADING_HALF_WINDOW = 50.0  # meters; the heading is the chord of the route this far behind and ahead

ROUNDABOUT_HEADING_M = 50.0  # the road bends right before the entry and after the exit, so look past that


def local_meters(points, origin) -> np.ndarray:
  """Equirectangular east/north meters of (longitude, latitude) points around an origin."""
  origin = np.asarray(origin, dtype=np.float64)
  scale = np.array([METERS_PER_DEGREE * np.cos(np.radians(origin[1])), METERS_PER_DEGREE])
  return (np.asarray(points, dtype=np.float64) - origin) * scale


def nearest_segment(starts: np.ndarray, ends: np.ndarray, point) -> tuple[int, float, float]:
  """(index, fraction along it, distance) of the closest spot on the segments, in the inputs' units."""
  ab = ends - starts
  t = np.clip(((point - starts) * ab).sum(axis=1) / np.maximum((ab * ab).sum(axis=1), 1e-12), 0, 1)
  d = np.linalg.norm(starts + t[:, None] * ab - point, axis=1)
  i = int(d.argmin())
  return i, float(t[i]), float(d[i])


def cumulative_distance(route: np.ndarray) -> np.ndarray:
  """Meters along [(longitude, latitude), ...]."""
  (lon1, lat1), (lon2, lat2) = route[:-1].T, route[1:].T
  steps = np.hypot((lon2 - lon1) * np.cos(np.radians((lat1 + lat2) / 2)), lat2 - lat1) * METERS_PER_DEGREE
  return np.r_[0.0, np.cumsum(steps)]


def along_path(path: np.ndarray, point) -> tuple[float, float]:
  """(meters along a (longitude, latitude) path to a point, and the point's distance from the path):
  the path up to the start of the nearest segment, then straight to the point."""
  local, p = local_meters(path, path[0]), local_meters(point, path[0])
  segment, _, lateral = nearest_segment(local[:-1], local[1:], p)
  return float(cumulative_distance(path)[segment] + np.linalg.norm(local_meters(point, path[segment]))), lateral


def _chord_heading(geometry, from_end):
  """Compass heading in degrees over the first or last stretch of a (longitude, latitude) path."""
  path = np.asarray(geometry, dtype=np.float64)
  if from_end:
    path = path[::-1]
  local = local_meters(path, path[0])
  reached = np.flatnonzero(np.linalg.norm(local, axis=1) >= ROUNDABOUT_HEADING_M)
  far = local[reached[0]] if len(reached) else local[-1]
  if not np.any(far):
    return None
  east, north = -far if from_end else far
  return float(np.degrees(np.arctan2(east, north)))


def roundabout_modifier(before, after, degrees=None):
  """
  Direction through a roundabout, from the roads before and after it, else from the banner's exit angle (180 is straight on).
  Mapbox's own modifier is only the direction of the entry, which is to the right for every exit.
  """
  into = _chord_heading(before, True) if before is not None else None
  out = _chord_heading(after, False) if after is not None else None
  if into is not None and out is not None:
    turn = (out - into + 540.0) % 360.0 - 180.0  # right is positive
  elif degrees is not None:
    turn = (180.0 - float(degrees) + 540.0) % 360.0 - 180.0
  else:
    return None
  return roundabout_direction(turn)


def roundabout_direction(turn: float) -> str:
  """Way through a roundabout from the change of heading in degrees, right positive."""
  if turn < -135.0 or turn > 160.0:  # a first exit can bend back sharply, but only a U-turn comes back on the left
    return 'uturn'
  if abs(turn) <= 45.0:
    return 'straight'
  return 'right' if turn > 0.0 else 'left'


class RouteTracker:
  """Progress of the ego along a route, in meters, and the map pose at that progress."""

  def __init__(self, route: np.ndarray):
    self.route = np.asarray(route, dtype=np.float64).reshape((-1, 2))
    self.path = local_meters(self.route, self.route[0])
    self.distance = cumulative_distance(self.route)
    self.progress = -np.inf  # the first fix may land anywhere on the route

  def project(self, longitude: float, latitude: float) -> float:
    """Advance to the nearest spot on the route within the window ahead of the previous progress."""
    near = np.flatnonzero((self.distance[1:] >= self.progress + PROJECTION_WINDOW[0]) & (self.distance[:-1] <= self.progress + PROJECTION_WINDOW[1]))
    if not len(near):  # only before the first fix, when the progress is still -inf
      near = np.arange(len(self.path) - 1)
    point = local_meters([longitude, latitude], self.route[0])
    segment, along, _ = nearest_segment(self.path[near], self.path[near + 1], point)
    segment = near[segment]
    self.progress = max(self.progress, self.distance[segment] + along * (self.distance[segment + 1] - self.distance[segment]))
    return self.progress

  def pose(self, progress: float) -> tuple[float, float, float]:
    """(longitude, latitude, bearing) on the route at a progress, headed along the +-50m chord."""
    ends = np.clip([progress - HEADING_HALF_WINDOW, progress, progress + HEADING_HALF_WINDOW], 0, self.distance[-1])
    (lon0, lon, lon1), (lat0, lat, lat1) = (np.interp(ends, self.distance, self.route[:, axis]) for axis in (0, 1))
    bearing = np.degrees(np.arctan2((lon1 - lon0) * np.cos(np.radians(lat0)), lat1 - lat0)) % 360
    return float(lon), float(lat), float(bearing)

  def snap(self, longitude: float, latitude: float) -> tuple[float, float, float]:
    return self.pose(self.project(longitude, latitude))
