"""Distance along a route from the car to the maneuvers still ahead of it.

A RouteStep's distance_m is the road driven after its maneuver, as in a Mapbox step,
so it says nothing about how far away the maneuver is.
"""
from __future__ import annotations

import numpy as np

from openpilot.selfdrive.heliora.mapfusion.schema import Maneuver
from openpilot.selfdrive.heliora.offline_nav import RoutePlan, UAEOfflineRouter
from openpilot.selfdrive.navigation.route import cumulative_distance, local_meters, nearest_segment

PASS_THROUGH_TYPES = ("", "continue", "new name")
REROUTE_OFFSET_M = 100.0


def locate(path: list[tuple[float, float]], lon: float, lat: float) -> tuple[int, float, float]:
  """(segment, fraction along it, lateral meters) of the closest spot on a (lon, lat) path."""
  local = local_meters(path, (lon, lat))
  return nearest_segment(local[:-1], local[1:], np.zeros(2))


class RouteLine:
  """Meters along a (lon, lat) path."""

  def __init__(self, path: list[tuple[float, float]]):
    self.path = path
    self.distance = cumulative_distance(np.asarray(path, dtype=np.float64))

  @property
  def length(self) -> float:
    return float(self.distance[-1])

  def project(self, lon: float, lat: float) -> tuple[float, float]:
    """(meters along the path, meters off it). Negative along the path before its first point."""
    segment, fraction, lateral = locate(self.path, lon, lat)
    if segment == 0 and fraction == 0.0:
      return -lateral, lateral
    start, end = self.distance[segment], self.distance[segment + 1]
    return float(start + fraction * (end - start)), lateral


def upcoming_maneuvers(plan: RoutePlan, lat: float, lon: float) -> list[Maneuver]:
  """Maneuvers ahead of the car, nearest first. Nodes the route just runs through are not maneuvers."""
  if not plan.valid:
    return []
  segment, fraction, lateral = locate([(s.lon, s.lat) for s in plan.steps], lon, lat)
  # Signed distance to the node that starts the current segment
  ahead = lateral if segment == 0 and fraction == 0.0 else -fraction * plan.steps[segment].distance_m
  out: list[Maneuver] = []
  for step in plan.steps[segment:]:
    passes_through = step.maneuver_type in PASS_THROUGH_TYPES and step.maneuver_modifier in ("", "straight")
    if ahead >= 0.0 and not passes_through:
      out.append(Maneuver(ahead, step.maneuver_type, step.maneuver_modifier, step.instruction))
    ahead += step.distance_m
  return out


class RouteFollower:
  """Keeps a route while the car drives it.

  Routing starts at the nearest node. Routing again on the way to a turn would soon start at the turn itself and lose it.
  """

  def __init__(self, router: UAEOfflineRouter):
    self.router = router
    self._plan = RoutePlan()
    self._dest: tuple[float, float] | None = None
    self._offset_m = 0.0  # closest the car has been: graph legs are straight and can start away from the car

  def route(self, lat: float, lon: float, dest_lat: float, dest_lon: float) -> RoutePlan:
    if self._plan.valid and self._dest == (dest_lat, dest_lon):
      offset_m = self._offset(lat, lon)
      if offset_m <= self._offset_m + REROUTE_OFFSET_M:
        self._offset_m = min(self._offset_m, offset_m)
        return self._plan
    self._plan = self.router.route(lat, lon, dest_lat, dest_lon)
    self._dest = (dest_lat, dest_lon)
    self._offset_m = self._offset(lat, lon) if self._plan.valid else 0.0
    return self._plan

  def _offset(self, lat: float, lon: float) -> float:
    return locate([(s.lon, s.lat) for s in self._plan.steps], lon, lat)[2]
