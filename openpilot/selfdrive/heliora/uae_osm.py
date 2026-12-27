"""
OpenStreetMap UAE spatial feature index for Heliora.

License notice:
  Map data derived from OpenStreetMap is licensed under the Open Database License (ODbL 1.0):
  © OpenStreetMap contributors (https://www.openstreetmap.org/copyright).
  Use tools/uae_signs/build_osm_uae.py to build a full UAE extract from Geofabrik's
  gcc-states-latest.osm.pbf or Overpass API. When no custom extract is provided,
  this loader falls back to the built-in verified seed file data/uae_seed_map.json.
"""
from __future__ import annotations

import datetime as dt
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any


EARTH_RADIUS_M = 6371000.0
DEFAULT_SEED_PATH = Path(__file__).resolve().parent / "data" / "uae_seed_map.json"


def haversine_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
  """Great-circle distance in meters between two WGS-84 coordinates."""
  p1, p2 = math.radians(lat1), math.radians(lat2)
  dp = math.radians(lat2 - lat1)
  dl = math.radians(lon2 - lon1)
  a = math.sin(dp / 2.0) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2.0) ** 2
  return 2.0 * EARTH_RADIUS_M * math.asin(min(1.0, math.sqrt(max(0.0, a))))


@dataclass(frozen=True)
class MapContext:
  corridor_speed_limit_kph: float = 0.0
  corridor_name: str = ""
  in_school_zone: bool = False
  school_zone_limit_kph: float = 0.0
  school_zone_name: str = ""
  in_tunnel: bool = False
  tunnel_name: str = ""
  tunnel_speed_limit_kph: float = 0.0
  near_toll_gate: bool = False
  toll_gate_name: str = ""
  toll_operator: str = ""
  near_roundabout: bool = False
  roundabout_name: str = ""
  roundabout_distance_m: float = float("inf")
  in_no_lane_change_zone: bool = False


class UAEMapIndex:
  """Lightweight offline spatial query engine for UAE OSM features."""

  def __init__(self, data: dict[str, Any]):
    self.metadata = data.get("metadata", {})
    self.speed_corridors = data.get("speed_corridors", [])
    self.toll_gates = data.get("toll_gates", [])
    self.tunnels = data.get("tunnels", [])
    self.roundabouts = data.get("roundabouts", [])
    self.school_zones = data.get("school_zones", [])
    self.no_lane_change_zones = data.get("no_lane_change_zones", [])

  @classmethod
  def load(cls, path: str | Path | None = None) -> UAEMapIndex:
    target = Path(path) if path is not None else DEFAULT_SEED_PATH
    if not target.exists():
      return cls({})
    with target.open("r", encoding="utf-8") as f:
      return cls(json.load(f))

  def query(self, lat: float, lon: float, on_date: dt.date | None = None,
            roundabout_lookahead_m: float = 150.0) -> MapContext:
    if not (math.isfinite(lat) and math.isfinite(lon)):
      return MapContext()
    check_date = on_date or dt.date.today()

    # 1. Speed corridors (pick lowest active speed limit if overlapping)
    corridor_lim = 0.0
    corridor_name = ""
    for c in self.speed_corridors:
      eff = c.get("effective_from")
      if eff:
        try:
          if check_date < dt.date.fromisoformat(eff):
            continue
        except ValueError:
          pass
      min_lat, min_lon, max_lat, max_lon = c["bbox"]
      if min_lat <= lat <= max_lat and min_lon <= lon <= max_lon:
        lim = float(c.get("maxspeed_kph", 0.0))
        if lim > 0.0 and (corridor_lim <= 0.0 or lim < corridor_lim):
          corridor_lim = lim
          corridor_name = str(c.get("name", ""))

    # 2. School zones
    in_sz = False
    sz_lim = 0.0
    sz_name = ""
    for sz in self.school_zones:
      d = haversine_m(lat, lon, float(sz["lat"]), float(sz["lon"]))
      if d <= float(sz.get("radius_m", 300.0)):
        in_sz = True
        sz_lim = float(sz.get("limit_kph", 30.0))
        sz_name = str(sz.get("name", ""))
        break

    # 3. Tunnels (also imply no-lane-change)
    in_tunnel = False
    tunnel_name = ""
    tunnel_lim = 0.0
    for tn in self.tunnels:
      d = haversine_m(lat, lon, float(tn["lat"]), float(tn["lon"]))
      if d <= float(tn.get("radius_m", 300.0)):
        in_tunnel = True
        tunnel_name = str(tn.get("name", ""))
        tunnel_lim = float(tn.get("maxspeed_kph", 0.0))
        break

    # 4. Toll gates (Salik / Darb)
    near_toll = False
    toll_name = ""
    toll_op = ""
    for tg in self.toll_gates:
      d = haversine_m(lat, lon, float(tg["lat"]), float(tg["lon"]))
      if d <= float(tg.get("radius_m", 120.0)):
        near_toll = True
        toll_name = str(tg.get("name", ""))
        toll_op = str(tg.get("operator", ""))
        break

    # 5. Roundabouts
    near_rb = False
    rb_name = ""
    rb_dist = float("inf")
    for rb in self.roundabouts:
      d = haversine_m(lat, lon, float(rb["lat"]), float(rb["lon"]))
      eff_dist = max(0.0, d - float(rb.get("radius_m", 40.0)))
      if eff_dist <= roundabout_lookahead_m and eff_dist < rb_dist:
        near_rb = True
        rb_name = str(rb.get("name", ""))
        rb_dist = eff_dist

    # 6. Explicit no-lane-change zones (or tunnels / immediate toll gantry approach)
    in_nlc = in_tunnel or near_toll
    if not in_nlc:
      for z in self.no_lane_change_zones:
        d = haversine_m(lat, lon, float(z["lat"]), float(z["lon"]))
        if d <= float(z.get("radius_m", 150.0)):
          in_nlc = True
          break

    return MapContext(
      corridor_speed_limit_kph=corridor_lim,
      corridor_name=corridor_name,
      in_school_zone=in_sz,
      school_zone_limit_kph=sz_lim,
      school_zone_name=sz_name,
      in_tunnel=in_tunnel,
      tunnel_name=tunnel_name,
      tunnel_speed_limit_kph=tunnel_lim,
      near_toll_gate=near_toll,
      toll_gate_name=toll_name,
      toll_operator=toll_op,
      near_roundabout=near_rb,
      roundabout_name=rb_name,
      roundabout_distance_m=rb_dist,
      in_no_lane_change_zone=in_nlc,
    )
