"""Confidence-weighted map fusion with freshness decay.

Map output may lower set speed and propose a lane. It must never command
hard braking or override vision / radar / DAS.
"""
from __future__ import annotations

import math
import time
from collections.abc import Iterable
from dataclasses import replace

from openpilot.selfdrive.heliora.mapfusion.schema import FusedMap, Incident, MapSnapshot, SpeedCamera
from openpilot.selfdrive.heliora.uae_osm import haversine_m

FRESH_HALFLIFE_S = 90.0
MAX_MAP_DECEL_HINT = -0.8  # advisory only; planner still takes min() with vision


def freshness_weight(age_s: float, stale: bool) -> float:
  w = math.exp(-max(0.0, age_s) / FRESH_HALFLIFE_S)
  return w * (0.35 if stale else 1.0)


def fuse_snapshots(snaps: Iterable[MapSnapshot], now: float | None = None) -> FusedMap:
  now = time.monotonic() if now is None else now
  fused = FusedMap()
  limit_votes: list[tuple[float, float]] = []  # kph, weight
  traffic_votes: list[tuple[float, float]] = []
  incidents: list[Incident] = []
  cameras: list[SpeedCamera] = []
  tesla_maneuver = None
  other_maneuver = None
  closed_weight = 0.0
  open_weight = 0.0

  for snap in snaps:
    age = max(0.0, now - snap.timestamp_s)
    w = snap.confidence * freshness_weight(age, snap.stale)
    if w <= 0.02:
      continue
    fused.sources_used.append(snap.source)
    if snap.stale:
      fused.offline = True
    if snap.speed_limit_kph > 0.0:
      limit_votes.append((snap.speed_limit_kph, w * (1.3 if snap.source in ("tesla", "tesla_fleet") else 1.0)))
    if snap.traffic_speed_kph > 0.0:
      traffic_votes.append((snap.traffic_speed_kph, w))
    if snap.maneuvers:
      if snap.source in ("tesla", "tesla_fleet") and tesla_maneuver is None:
        tesla_maneuver = snap.maneuvers[0]
      elif other_maneuver is None:
        other_maneuver = snap.maneuvers[0]
    if snap.route_closed:
      closed_weight += w
    else:
      open_weight += w
    for inc in snap.incidents:
      inc.age_s = age + inc.age_s
      if inc.age_s > 600.0:
        continue  # drop stale incidents
      incidents.append(inc)
    cameras.extend(snap.cameras)

  if limit_votes:
    # Never exceed the lowest confident limit; agreement raises confidence
    fused.speed_limit_kph = min(k for k, _w in limit_votes)
    agree = sum(1 for k, _w in limit_votes if abs(k - fused.speed_limit_kph) <= 5.0)
    fused.speed_limit_confidence = min(1.0, sum(w for _k, w in limit_votes) / max(1.0, len(limit_votes)) + 0.1 * (agree - 1))
  if traffic_votes:
    fused.traffic_speed_kph = min(k for k, _w in traffic_votes)

  fused.next_maneuver = tesla_maneuver or other_maneuver
  fused.incidents = _dedupe_incidents(incidents)
  fused.cameras = cameras
  fused.route_closed = closed_weight > open_weight and closed_weight > 0.4

  cap = fused.speed_limit_kph if fused.speed_limit_kph > 0.0 else 0.0
  if fused.traffic_speed_kph > 0.0:
    cap = min(cap, fused.traffic_speed_kph + 10.0) if cap > 0.0 else fused.traffic_speed_kph + 10.0
  for cam in fused.cameras:
    if cam.distance_m < 250.0 and cam.limit_kph > 0.0:
      cap = min(cap, cam.limit_kph) if cap > 0.0 else cam.limit_kph
      fused.advisory = "Speed camera ahead"
  for inc in fused.incidents:
    if inc.distance_m < 300.0 and inc.kind in ("accident", "closure", "hazard", "object", "roadworks", "pothole"):
      slow = 40.0 if inc.kind != "closure" else 25.0
      cap = min(cap, slow) if cap > 0.0 else slow
      fused.advisory = fused.advisory or f"{inc.kind} ahead"
      if inc.kind in ("closure", "accident", "object"):
        fused.lane_desire = "laneChangeLeft"
  if fused.route_closed:
    fused.advisory = "Closure ahead: follow alternate route"
    cap = min(cap, 30.0) if cap > 0.0 else 30.0
  fused.v_cap_kph = cap
  if fused.next_maneuver and fused.next_maneuver.modifier in ("left", "right"):
    fused.lane_desire = "laneChangeLeft" if fused.next_maneuver.modifier == "left" else "laneChangeRight"
  return fused


def _dedupe_incidents(items: list[Incident]) -> list[Incident]:
  out: list[Incident] = []
  for inc in items:
    matched = False
    for prev in out:
      if prev.kind == inc.kind and abs(prev.lat - inc.lat) < 0.002 and abs(prev.lon - inc.lon) < 0.002:
        prev.confidence = min(1.0, prev.confidence + 0.15)
        prev.distance_m = min(prev.distance_m, inc.distance_m)
        matched = True
        break
    if not matched:
      out.append(inc)
  return out


class MapFusionEngine:
  def __init__(self, providers: list | None = None):
    self.providers = providers or []

  def update(self, lat: float, lon: float, dest: tuple[float, float] | None = None, now: float | None = None) -> FusedMap:
    now = time.monotonic() if now is None else now
    snaps = []
    offline = False
    for p in self.providers:
      try:
        snap = p.fetch(lat, lon, dest, now)
      except Exception:
        snap = MapSnapshot(source=getattr(p, "name", "unknown"), timestamp_s=now, confidence=0.0, stale=True)
      if snap.stale or snap.confidence <= 0.0:
        offline = True
      snaps.append(snap)
    fused = fuse_snapshots(snaps, now)
    fused.offline = fused.offline or offline
    fused.position = (lat, lon)
    return fused


def advance(fused: FusedMap, lat: float, lon: float) -> FusedMap:
  """Fusion refreshes every few seconds. Bring the next maneuver's distance up to the car's position now."""
  if fused.next_maneuver is None or fused.position is None:
    return fused
  ahead_m = fused.next_maneuver.distance_m - haversine_m(*fused.position, lat, lon)
  if ahead_m >= 0.0:
    return replace(fused, next_maneuver=replace(fused.next_maneuver, distance_m=ahead_m))
  # Passed. Its lane hint goes with it; a hint for a closure stays.
  passed = fused.next_maneuver.modifier in ("left", "right")
  return replace(fused, next_maneuver=None, lane_desire="none" if passed else fused.lane_desire)
