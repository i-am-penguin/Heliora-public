"""Common schema for pluggable map providers."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


INCIDENT_TYPES = (
  "accident", "closure", "hazard", "pothole", "roadworks", "object", "camera", "jam",
)


@dataclass
class Maneuver:
  distance_m: float
  maneuver_type: str
  modifier: str
  instruction: str = ""


@dataclass
class Incident:
  kind: str
  lat: float
  lon: float
  distance_m: float = float("inf")
  confidence: float = 0.5
  source: str = ""
  description: str = ""
  age_s: float = 0.0


@dataclass
class SpeedCamera:
  lat: float
  lon: float
  distance_m: float = float("inf")
  limit_kph: float = 0.0
  source: str = "osm"
  confidence: float = 0.7


@dataclass
class MapSnapshot:
  source: str
  timestamp_s: float
  speed_limit_kph: float = 0.0
  traffic_speed_kph: float = 0.0
  maneuvers: list[Maneuver] = field(default_factory=list)
  geometry: list[tuple[float, float]] = field(default_factory=list)  # lon, lat
  incidents: list[Incident] = field(default_factory=list)
  cameras: list[SpeedCamera] = field(default_factory=list)
  route_closed: bool = False
  confidence: float = 0.5
  stale: bool = False
  raw: dict[str, Any] = field(default_factory=dict)


@dataclass
class FusedMap:
  speed_limit_kph: float = 0.0
  speed_limit_confidence: float = 0.0
  traffic_speed_kph: float = 0.0
  next_maneuver: Maneuver | None = None
  incidents: list[Incident] = field(default_factory=list)
  cameras: list[SpeedCamera] = field(default_factory=list)
  route_closed: bool = False
  sources_used: list[str] = field(default_factory=list)
  offline: bool = False
  advisory: str = ""
  v_cap_kph: float = 0.0
  lane_desire: str = "none"
  position: tuple[float, float] | None = None  # (lat, lon) that the distances are measured from
