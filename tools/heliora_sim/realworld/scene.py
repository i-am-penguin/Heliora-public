"""Real-log scene geometry: polyline roads, Frenet projection, and agent tracks."""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from tools.heliora_sim.physics import DEFAULT_LANE_WIDTH_M, Road, RoadSegment


def _as_xy(xy: np.ndarray) -> np.ndarray:
  arr = np.asarray(xy, dtype=np.float64)
  if arr.ndim != 2 or arr.shape[1] < 2:
    raise ValueError("centerline must be (N, 2+)")
  return arr[:, :2]


def polyline_arc(xy: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
  """Return cumulative s, heading, and curvature for a 2D polyline."""
  pts = _as_xy(xy)
  if len(pts) < 2:
    pts = np.vstack([pts, pts + np.array([1.0, 0.0])])
  delta = np.diff(pts, axis=0)
  ds = np.linalg.norm(delta, axis=1)
  ds = np.maximum(ds, 1e-4)
  s = np.concatenate([[0.0], np.cumsum(ds)])
  heading = np.zeros(len(pts), dtype=np.float64)
  heading[:-1] = np.arctan2(delta[:, 1], delta[:, 0])
  heading[-1] = heading[-2]
  # unwrap then curvature = dpsi / ds
  heading = np.unwrap(heading)
  curv = np.zeros(len(pts), dtype=np.float64)
  if len(pts) >= 3:
    dpsi = np.diff(heading)
    curv[1:-1] = (dpsi[:-1] + dpsi[1:]) / (ds[:-1] + ds[1:])
    curv[0] = dpsi[0] / ds[0]
    curv[-1] = dpsi[-1] / ds[-1]
  curv = np.clip(curv, -0.08, 0.08)
  return s, heading, curv


def ecef_to_enu(positions: np.ndarray) -> np.ndarray:
  """Convert ECEF (N,3) to local ENU metres relative to the first sample."""
  pos = np.asarray(positions, dtype=np.float64)
  x, y, z = pos[0]
  lon = math.atan2(y, x)
  hyp = math.hypot(x, y)
  lat = math.atan2(z, hyp)
  sl, cl = math.sin(lon), math.cos(lon)
  sb, cb = math.sin(lat), math.cos(lat)
  rot = np.array([
    [-sl, cl, 0.0],
    [-sb * cl, -sb * sl, cb],
    [cb * cl, cb * sl, sb],
  ], dtype=np.float64)
  return (rot @ (pos - pos[0]).T).T


@dataclass
class AgentTrack:
  agent_id: str
  t: np.ndarray
  x: np.ndarray
  y: np.ndarray
  yaw: np.ndarray
  v: np.ndarray
  length_m: float = 4.6
  width_m: float = 1.90
  kind: str = "car"

  def sample(self, t: float) -> tuple[float, float, float, float]:
    if len(self.t) == 0:
      return 0.0, 0.0, 0.0, 0.0
    tt = float(np.clip(t, self.t[0], self.t[-1]))
    x = float(np.interp(tt, self.t, self.x))
    y = float(np.interp(tt, self.t, self.y))
    yaw = float(np.interp(tt, self.t, np.unwrap(self.yaw)))
    v = float(np.interp(tt, self.t, self.v))
    return x, y, yaw, v


@dataclass
class RealScene:
  scene_id: str
  source: str
  duration_s: float
  centerline_xy: np.ndarray
  lane_width_m: float = DEFAULT_LANE_WIDTH_M
  ego_t: np.ndarray = field(default_factory=lambda: np.zeros(1))
  ego_xy: np.ndarray = field(default_factory=lambda: np.zeros((1, 2)))
  ego_yaw: np.ndarray = field(default_factory=lambda: np.zeros(1))
  ego_v: np.ndarray = field(default_factory=lambda: np.array([15.0]))
  agents: list[AgentTrack] = field(default_factory=list)
  video_path: Path | None = None
  video_fps: float = 20.0
  tags: list[str] = field(default_factory=list)
  notes: str = ""

  def __post_init__(self) -> None:
    self.centerline_xy = _as_xy(self.centerline_xy)
    self.s, self.heading, self.curvature = polyline_arc(self.centerline_xy)
    self.duration_s = float(max(4.0, min(self.duration_s, 40.0)))

  @property
  def length_m(self) -> float:
    return float(self.s[-1])

  def xy_at_s(self, s: float) -> tuple[float, float, float]:
    s = float(np.clip(s, 0.0, self.s[-1]))
    x = float(np.interp(s, self.s, self.centerline_xy[:, 0]))
    y = float(np.interp(s, self.s, self.centerline_xy[:, 1]))
    h = float(np.interp(s, self.s, self.heading))
    return x, y, h

  def curvature_at_s(self, s: float) -> float:
    s = float(np.clip(s, 0.0, self.s[-1]))
    return float(np.interp(s, self.s, self.curvature))

  def project(self, x: float, y: float) -> tuple[float, float, float]:
    """Return (s, d, heading) with +d to the left of the centerline."""
    pts = self.centerline_xy
    best_d2 = 1e18
    best = (0.0, 0.0, 0.0)
    p = np.array([x, y], dtype=np.float64)
    for i in range(len(pts) - 1):
      a = pts[i]
      b = pts[i + 1]
      ab = b - a
      lab2 = float(np.dot(ab, ab))
      u = 0.0 if lab2 < 1e-12 else float(np.clip(np.dot(p - a, ab) / lab2, 0.0, 1.0))
      q = a + u * ab
      dxy = p - q
      d2 = float(np.dot(dxy, dxy))
      if d2 < best_d2:
        best_d2 = d2
        tang = ab / max(math.sqrt(lab2), 1e-9)
        # left normal
        left = np.array([-tang[1], tang[0]])
        d = float(np.dot(dxy, left))
        s = float(self.s[i] + u * (self.s[i + 1] - self.s[i]))
        # Extrapolate past the logged polyline so agents behind the start
        # keep a negative s instead of collapsing onto the ego spawn.
        if i == 0 and u <= 0.0:
          s = float(np.dot(p - a, tang))
        elif i == len(pts) - 2 and u >= 1.0:
          s = float(self.s[-1] + np.dot(p - b, tang))
        heading = math.atan2(tang[1], tang[0])
        best = (s, d, heading)
    return best

  def to_road(self) -> Road:
    segs: list[RoadSegment] = []
    for i in range(len(self.s) - 1):
      ds = float(self.s[i + 1] - self.s[i])
      k = float(self.curvature[i])
      segs.append(RoadSegment(max(ds, 0.05), lambda _s, kk=k: kk))
    if not segs:
      segs = [RoadSegment(50.0, lambda _s: 0.0)]
    return Road(segs, lane_width_m=self.lane_width_m)

  def ego_speed_at(self, t: float) -> float:
    if len(self.ego_t) == 0:
      return 15.0
    return float(np.interp(t, self.ego_t, self.ego_v))
