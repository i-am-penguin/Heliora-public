"""v7 speed-bump gate: off above 40 km/h, off on highway-class roads, and no slowing
unless a mapped bump ahead agrees with the camera, or the camera alone is very sure.

The existing bump planner still does the smooth slowdown. This gate only decides
which camera detections are allowed to reach it. It never acts when HelioraSpeedBumps
is off, because bumpd does not publish then.
"""
from __future__ import annotations

import gzip
import math
import struct
from pathlib import Path

from openpilot.selfdrive.heliora.speed_bump_vision import SeenBump

MAX_BUMP_SPEED = 40.0 / 3.6  # m/s; fully off above this
MAP_AHEAD_M = 60.0
MAP_BEHIND_M = 8.0
HEADING_TOL_DEG = 50.0
HIGHWAY_NEAR_M = 28.0
MAP_CAMERA_PROB = 0.561212  # YOLOv8n, zero false alarms on map-near negative frames
CAMERA_SURE_PROB = 0.754133  # YOLOv8n, zero false alarms on all 681 negative frames
CAMERA_SURE_FRAMES = 5  # same consecutive-look count the bump tracker already needs

HIGHWAY_CLASSES = {
  "motorway", "motorway_link", "trunk", "trunk_link", "primary", "primary_link",
}
HIGHWAY_IDS = ["motorway", "motorway_link", "trunk", "trunk_link", "primary", "primary_link"]

DATA = Path(__file__).resolve().parent / "data"
BUMP_FILE = DATA / "uae_speed_bumps.bin.gz"
HIGHWAY_FILE = DATA / "uae_highway_class.bin.gz"


def _read_points(path: Path, magic: bytes, with_class: bool) -> list[tuple[float, float, int]]:
  if not path.exists():
    return []
  raw = gzip.open(path, "rb").read() if path.suffix == ".gz" else path.read_bytes()
  if not raw.startswith(magic):
    return []
  n = struct.unpack_from("<I", raw, len(magic))[0]
  off = len(magic) + 4
  pts = []
  for _ in range(n):
    if with_class:
      lat_i, lon_i, _kind, klass = struct.unpack_from("<iiBB", raw, off)
      off += 10
      pts.append((lat_i / 1e7, lon_i / 1e7, klass))
    else:
      lat_i, lon_i, klass = struct.unpack_from("<iiB", raw, off)
      off += 9
      pts.append((lat_i / 1e7, lon_i / 1e7, klass))
  return pts


def _hav_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
  r = 6371000.0
  p1, p2 = math.radians(lat1), math.radians(lat2)
  dp = p2 - p1
  dl = math.radians(lon2 - lon1)
  a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
  return 2 * r * math.asin(min(1.0, math.sqrt(a)))


def _bearing_deg(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
  p1, p2 = math.radians(lat1), math.radians(lat2)
  dl = math.radians(lon2 - lon1)
  y = math.sin(dl) * math.cos(p2)
  x = math.cos(p1) * math.sin(p2) - math.sin(p1) * math.cos(p2) * math.cos(dl)
  return (math.degrees(math.atan2(y, x)) + 360.0) % 360.0


def _angle_diff(a: float, b: float) -> float:
  d = abs(a - b) % 360.0
  return min(d, 360.0 - d)


class _Grid:
  def __init__(self, pts: list[tuple[float, float, int]], cell: float = 0.01) -> None:
    self.cell = cell
    self.grid: dict[tuple[int, int], list[tuple[float, float, int]]] = {}
    for p in pts:
      self.grid.setdefault((int(p[0] / cell), int(p[1] / cell)), []).append(p)

  def near(self, lat: float, lon: float, radius_m: float) -> list[tuple[float, float, int, float]]:
    span = max(1, int(radius_m / 800.0) + 1)
    ci, cj = int(lat / self.cell), int(lon / self.cell)
    out = []
    for di in range(-span, span + 1):
      for dj in range(-span, span + 1):
        for p in self.grid.get((ci + di, cj + dj), []):
          d = _hav_m(lat, lon, p[0], p[1])
          if d <= radius_m:
            out.append((p[0], p[1], p[2], d))
    return out


class BumpGateV7:
  """Decides whether bump slowing is allowed, and filters camera detections."""

  def __init__(self, bump_path: Path = BUMP_FILE, highway_path: Path = HIGHWAY_FILE) -> None:
    self.bumps = _Grid(_read_points(bump_path, b"HBMP1", True))
    self.highways = _Grid(_read_points(highway_path, b"HHWY1", False))
    self.sure_frames = 0

  def road_is_highway(self, lat: float | None, lon: float | None) -> bool:
    if lat is None or lon is None:
      return False
    return len(self.highways.near(lat, lon, HIGHWAY_NEAR_M)) > 0

  def mapped_ahead(self, lat: float, lon: float, heading_deg: float) -> bool:
    for blat, blon, klass, dist in self.bumps.near(lat, lon, MAP_AHEAD_M):
      if klass == 1:  # mapped only on motorway/trunk/primary
        continue
      brg = _bearing_deg(lat, lon, blat, blon)
      if _angle_diff(brg, heading_deg) <= HEADING_TOL_DEG or dist <= MAP_BEHIND_M:
        return True
    return False

  def allowed(self, v_ego: float, lat: float | None, lon: float | None, road_class: str | None = None) -> bool:
    if v_ego > MAX_BUMP_SPEED:
      return False
    if road_class is not None and road_class in HIGHWAY_CLASSES:
      return False
    if self.road_is_highway(lat, lon):
      return False
    return True

  def filter_bumps(self, bumps: list[SeenBump] | None, v_ego: float, lat: float | None, lon: float | None,
                   heading_deg: float | None, road_class: str | None = None) -> list[SeenBump] | None:
    """Return detections the bump planner may use, or an empty list to stop slowing."""
    if not self.allowed(v_ego, lat, lon, road_class):
      self.sure_frames = 0
      return []
    if bumps is None:
      return None
    mapped = False
    if lat is not None and lon is not None and heading_deg is not None:
      mapped = self.mapped_ahead(lat, lon, heading_deg)
    if mapped:
      kept = [b for b in bumps if b.prob >= MAP_CAMERA_PROB]
      self.sure_frames = 0
      return kept
    sure = [b for b in bumps if b.prob >= CAMERA_SURE_PROB]
    if sure:
      self.sure_frames += 1
    else:
      self.sure_frames = 0
    if self.sure_frames >= CAMERA_SURE_FRAMES:
      return sure
    return []
