"""Pluggable map providers. Network calls are optional and fail soft."""
from __future__ import annotations

import json
import os
import urllib.error
import urllib.parse
import urllib.request
from typing import Any

from openpilot.selfdrive.heliora.mapfusion.cache import MapCache
from openpilot.selfdrive.heliora.mapfusion.schema import Incident, Maneuver, MapSnapshot, SpeedCamera
from openpilot.selfdrive.heliora.offline_nav import UAEOfflineRouter
from openpilot.selfdrive.heliora.uae_osm import haversine_m

HTTP_TIMEOUT_S = 4.0


def _http_json(url: str, *, data: bytes | None = None, headers: dict[str, str] | None = None) -> Any:
  req = urllib.request.Request(url, data=data, headers=headers or {}, method="POST" if data else "GET")
  with urllib.request.urlopen(req, timeout=HTTP_TIMEOUT_S) as resp:
    return json.loads(resp.read().decode("utf-8"))


def _key(params, name: str, env: str) -> str:
  if params is not None:
    try:
      raw = params.get(name, return_default=True)
      if raw:
        return raw.decode() if isinstance(raw, (bytes, bytearray)) else str(raw)
    except Exception:
      pass
  return os.environ.get(env, "") or ""


class MapProvider:
  name = "base"

  def fetch(self, lat: float, lon: float, dest: tuple[float, float] | None, now: float) -> MapSnapshot:
    raise NotImplementedError


class TeslaNavProvider(MapProvider):
  name = "tesla"

  def __init__(self, params=None):
    self.params = params

  def fetch(self, lat: float, lon: float, dest: tuple[float, float] | None, now: float) -> MapSnapshot:
    snap = MapSnapshot(source=self.name, timestamp_s=now, confidence=0.9)
    p = self.params
    if p is None:
      snap.stale = True
      snap.confidence = 0.0
      return snap
    try:
      seen = bool(p.get_bool("HelioraTeslaNavSeen"))
      active = bool(p.get_bool("HelioraTeslaNavActive"))
      dist = float(p.get("HelioraTeslaNextBranchM", return_default=True) or 0.0)
      left = bool(p.get_bool("HelioraTeslaNextLeft"))
      right = bool(p.get_bool("HelioraTeslaNextRight"))
      lim = float(p.get("HelioraTeslaMapSpeedKph", return_default=True) or 0.0)
    except Exception:
      snap.stale = True
      snap.confidence = 0.0
      return snap
    if not seen:
      snap.confidence = 0.0
      return snap
    snap.speed_limit_kph = lim
    if active or dist > 0.0:
      if right and not left:
        snap.maneuvers.append(Maneuver(dist or 80.0, "off ramp", "right", "Tesla nav exit right"))
      elif left and not right:
        snap.maneuvers.append(Maneuver(dist or 80.0, "off ramp", "left", "Tesla nav exit left"))
    return snap


class OsmProvider(MapProvider):
  name = "osm"

  def __init__(self, cameras: list[SpeedCamera] | None = None, router: UAEOfflineRouter | None = None):
    self.router = router if router is not None else UAEOfflineRouter()
    self.cameras = cameras if cameras is not None else load_osm_cameras()

  def fetch(self, lat: float, lon: float, dest: tuple[float, float] | None, now: float) -> MapSnapshot:
    snap = MapSnapshot(source=self.name, timestamp_s=now, confidence=0.55)
    if dest is not None:
      plan = self.router.route(lat, lon, dest[0], dest[1])
      if plan.valid:
        snap.geometry = plan.geometry
        for step in plan.steps[:8]:
          snap.maneuvers.append(Maneuver(step.distance_m, step.maneuver_type, step.maneuver_modifier, step.instruction))
    for cam in self.cameras:
      d = haversine_m(lat, lon, cam.lat, cam.lon)
      if d < 800.0:
        snap.cameras.append(SpeedCamera(cam.lat, cam.lon, d, cam.limit_kph, "osm", 0.7))
    return snap


class GoogleProvider(MapProvider):
  name = "google"

  def __init__(self, params=None, cache: MapCache | None = None):
    self.params = params
    self.cache = cache or MapCache()
    self._last_call = 0.0

  def fetch(self, lat: float, lon: float, dest: tuple[float, float] | None, now: float) -> MapSnapshot:
    snap = MapSnapshot(source=self.name, timestamp_s=now, confidence=0.8)
    key = _key(self.params, "HelioraGoogleMapsKey", "HELIORA_GOOGLE_MAPS_KEY")
    if not key or dest is None:
      cached, stale = self.cache.get_stale_ok("google")
      if cached:
        return _snapshot_from_dict(cached, self.name, now, stale)
      snap.confidence = 0.0
      return snap
    if now - self._last_call < 8.0:
      cached, stale = self.cache.get_stale_ok("google")
      if cached:
        return _snapshot_from_dict(cached, self.name, now, stale)
    try:
      body = json.dumps({
        "origin": {"location": {"latLng": {"latitude": lat, "longitude": lon}}},
        "destination": {"location": {"latLng": {"latitude": dest[0], "longitude": dest[1]}}},
        "travelMode": "DRIVE",
        "routingPreference": "TRAFFIC_AWARE",
      }).encode()
      data = _http_json(
        "https://routes.googleapis.com/directions/v2:computeRoutes",
        data=body,
        headers={"Content-Type": "application/json", "X-Goog-Api-Key": key,
                 "X-Goog-FieldMask": "routes.duration,routes.distanceMeters,routes.polyline.encodedPolyline"},
      )
      self._last_call = now
      routes = data.get("routes") or []
      if routes:
        snap.raw = {"distanceMeters": routes[0].get("distanceMeters"), "duration": routes[0].get("duration")}
      # Roads speedLimits is a separate billed SKU; cache aggressively
      path = f"{lat:.5f},{lon:.5f}"
      sl = _http_json(f"https://roads.googleapis.com/v1/speedLimits?path={urllib.parse.quote(path)}&units=KPH&key={urllib.parse.quote(key)}")
      limits = sl.get("speedLimits") or []
      if limits:
        snap.speed_limit_kph = float(limits[0].get("speedLimit") or 0.0)
      self.cache.put("google", _snapshot_to_dict(snap))
    except (urllib.error.URLError, TimeoutError, ValueError, KeyError, json.JSONDecodeError):
      cached, stale = self.cache.get_stale_ok("google")
      if cached:
        return _snapshot_from_dict(cached, self.name, now, True)
      snap.confidence = 0.0
      snap.stale = True
    return snap


class WazeProvider(MapProvider):
  """Official Waze for Cities / Partner feed only. No live-map scraping."""
  name = "waze"

  def __init__(self, params=None, cache: MapCache | None = None):
    self.params = params
    self.cache = cache or MapCache()

  def fetch(self, lat: float, lon: float, dest: tuple[float, float] | None, now: float) -> MapSnapshot:
    snap = MapSnapshot(source=self.name, timestamp_s=now, confidence=0.75)
    url = _key(self.params, "HelioraWazeFeedUrl", "HELIORA_WAZE_FEED_URL")
    if not url:
      cached, stale = self.cache.get_stale_ok("waze")
      if cached:
        return _snapshot_from_dict(cached, self.name, now, stale)
      snap.confidence = 0.0
      return snap
    try:
      data = _http_json(url)
      for alert in data.get("alerts") or []:
        loc = alert.get("location") or {}
        alat = float(loc.get("y") or loc.get("lat") or 0.0)
        alon = float(loc.get("x") or loc.get("lon") or 0.0)
        kind = _waze_kind(str(alert.get("type") or ""), str(alert.get("subtype") or ""))
        d = haversine_m(lat, lon, alat, alon) if alat and alon else float("inf")
        if d < 1500.0:
          snap.incidents.append(Incident(kind, alat, alon, d, float(alert.get("confidence") or 5) / 10.0, "waze",
                                         str(alert.get("subtype") or alert.get("type") or "")))
          if kind == "closure":
            snap.route_closed = True
      for jam in data.get("jams") or []:
        spd = _waze_jam_kph(jam)
        if spd > 0.0:
          snap.traffic_speed_kph = spd if snap.traffic_speed_kph <= 0.0 else min(snap.traffic_speed_kph, spd)
      for irr in data.get("irregularities") or []:
        spd = float(irr.get("speed") or 0.0)  # irregularities: km/h
        if spd > 0.0:
          snap.traffic_speed_kph = spd if snap.traffic_speed_kph <= 0.0 else min(snap.traffic_speed_kph, spd)
      self.cache.put("waze", _snapshot_to_dict(snap))
    except (urllib.error.URLError, TimeoutError, ValueError, json.JSONDecodeError):
      cached, stale = self.cache.get_stale_ok("waze")
      if cached:
        return _snapshot_from_dict(cached, self.name, now, True)
      snap.confidence = 0.0
      snap.stale = True
    return snap


class HereProvider(MapProvider):
  name = "here"

  def __init__(self, params=None, cache: MapCache | None = None):
    self.params = params
    self.cache = cache or MapCache()

  def fetch(self, lat: float, lon: float, dest: tuple[float, float] | None, now: float) -> MapSnapshot:
    snap = MapSnapshot(source=self.name, timestamp_s=now, confidence=0.7)
    key = _key(self.params, "HelioraHereKey", "HELIORA_HERE_KEY")
    if not key:
      cached, stale = self.cache.get_stale_ok("here")
      return _snapshot_from_dict(cached, self.name, now, stale) if cached else snap
    try:
      url = (
        f"https://data.traffic.hereapi.com/v7/incidents?in=circle:{lat},{lon};r=2000"
        + f"&locationReferencing=shape&apiKey={urllib.parse.quote(key)}"
      )
      data = _http_json(url)
      for item in data.get("results") or []:
        details = item.get("incidentDetails") or {}
        kind = _here_kind(str(details.get("type") or ""))
        shape = ((item.get("location") or {}).get("shape") or {}).get("links") or []
        ilat, ilon = lat, lon
        if shape and shape[0].get("points"):
          pt = shape[0]["points"][0]
          ilat, ilon = float(pt.get("lat", lat)), float(pt.get("lng", lon))
        d = haversine_m(lat, lon, ilat, ilon)
        snap.incidents.append(Incident(kind, ilat, ilon, d, 0.7, "here", str(details.get("description") or "")))
        if kind == "closure":
          snap.route_closed = True
      self.cache.put("here", _snapshot_to_dict(snap))
    except (urllib.error.URLError, TimeoutError, ValueError, json.JSONDecodeError):
      cached, stale = self.cache.get_stale_ok("here")
      if cached:
        return _snapshot_from_dict(cached, self.name, now, True)
      snap.stale = True
      snap.confidence = 0.0
    return snap


class TomTomProvider(MapProvider):
  name = "tomtom"

  def __init__(self, params=None, cache: MapCache | None = None):
    self.params = params
    self.cache = cache or MapCache()

  def fetch(self, lat: float, lon: float, dest: tuple[float, float] | None, now: float) -> MapSnapshot:
    snap = MapSnapshot(source=self.name, timestamp_s=now, confidence=0.7)
    key = _key(self.params, "HelioraTomTomKey", "HELIORA_TOMTOM_KEY")
    if not key:
      cached, stale = self.cache.get_stale_ok("tomtom")
      return _snapshot_from_dict(cached, self.name, now, stale) if cached else snap
    try:
      bbox = f"{lon-0.03},{lat-0.03},{lon+0.03},{lat+0.03}"
      fields = urllib.parse.quote("{incidents{type,geometry{type,coordinates},properties{iconCategory,magnitudeOfDelay}}}")
      url = f"https://api.tomtom.com/traffic/services/5/incidentDetails?key={urllib.parse.quote(key)}&bbox={bbox}&fields={fields}"
      data = _http_json(url)
      for inc in data.get("incidents") or []:
        props = inc.get("properties") or {}
        geom = inc.get("geometry") or {}
        coords = geom.get("coordinates") or [lon, lat]
        if coords and isinstance(coords[0], list):
          coords = coords[0]
        ilon, ilat = float(coords[0]), float(coords[1])
        kind = _tomtom_kind(int(props.get("iconCategory") or 0))
        d = haversine_m(lat, lon, ilat, ilon)
        snap.incidents.append(Incident(kind, ilat, ilon, d, 0.7, "tomtom", str(props.get("iconCategory"))))
        if kind == "closure":
          snap.route_closed = True
      self.cache.put("tomtom", _snapshot_to_dict(snap))
    except (urllib.error.URLError, TimeoutError, ValueError, json.JSONDecodeError, IndexError):
      cached, stale = self.cache.get_stale_ok("tomtom")
      if cached:
        return _snapshot_from_dict(cached, self.name, now, True)
      snap.stale = True
      snap.confidence = 0.0
    return snap


def _waze_jam_kph(jam: dict) -> float:
  if jam.get("speedKMH") not in (None, ""):
    return float(jam.get("speedKMH") or 0.0)
  if jam.get("speedKPH") not in (None, ""):
    return float(jam.get("speedKPH") or 0.0)
  # Official feed: jam `speed` is m/s for historical reasons
  spd = float(jam.get("speed") or 0.0)
  return spd * 3.6 if spd > 0.0 else 0.0


def parse_waze_deeplink(url: str) -> tuple[float, float] | None:
  """Parse an official Waze deep link (https://waze.com/ul?ll=lat,lon)."""
  if not url:
    return None
  try:
    parsed = urllib.parse.urlparse(url.strip())
  except Exception:
    return None
  host = (parsed.netloc or "").lower()
  if host not in ("waze.com", "www.waze.com") and parsed.scheme not in ("waze",):
    return None
  qs = urllib.parse.parse_qs(parsed.query)
  ll = (qs.get("ll") or [""])[0]
  if "," not in ll:
    return None
  lat_s, lon_s = ll.split(",", 1)
  try:
    lat, lon = float(lat_s), float(lon_s)
  except ValueError:
    return None
  if abs(lat) < 0.1 and abs(lon) < 0.1:
    return None
  return lat, lon


def decode_waze_fixture(data: dict, lat: float, lon: float, now: float) -> MapSnapshot:
  """Parse a Waze for Cities JSON payload without a network call."""
  snap = MapSnapshot(source="waze", timestamp_s=now, confidence=0.75)
  for alert in data.get("alerts") or []:
    loc = alert.get("location") or {}
    alat = float(loc.get("y") or loc.get("lat") or 0.0)
    alon = float(loc.get("x") or loc.get("lon") or 0.0)
    kind = _waze_kind(str(alert.get("type") or ""), str(alert.get("subtype") or ""))
    d = haversine_m(lat, lon, alat, alon) if alat and alon else float("inf")
    if d < 1500.0:
      snap.incidents.append(Incident(kind, alat, alon, d, float(alert.get("confidence") or 5) / 10.0, "waze",
                                     str(alert.get("subtype") or alert.get("type") or "")))
      if kind == "closure":
        snap.route_closed = True
  for jam in data.get("jams") or []:
    spd = _waze_jam_kph(jam)
    if spd > 0.0:
      snap.traffic_speed_kph = spd if snap.traffic_speed_kph <= 0.0 else min(snap.traffic_speed_kph, spd)
  return snap


def _waze_kind(typ: str, subtype: str) -> str:
  t = (typ + " " + subtype).upper()
  if "CLOSED" in t or "CLOSURE" in t:
    return "closure"
  if "ACCIDENT" in t:
    return "accident"
  if "HAZARD" in t and "POTHOLE" in t:
    return "pothole"
  if "CONSTRUCTION" in t or "ROADWORK" in t:
    return "roadworks"
  if "OBJECT" in t:
    return "object"
  if "CAMERA" in t or "POLICE" in t:
    return "camera"
  if "JAM" in t:
    return "jam"
  return "hazard"


def _here_kind(typ: str) -> str:
  t = typ.lower()
  if "clos" in t:
    return "closure"
  if "accident" in t:
    return "accident"
  if "construct" in t or "roadwork" in t:
    return "roadworks"
  return "hazard"


def _tomtom_kind(cat: int) -> str:
  # TomTom iconCategory: 1 accident, 6 jam, 7 lane closed, 8 road closed, 9 roadworks
  return {1: "accident", 6: "jam", 7: "closure", 8: "closure", 9: "roadworks"}.get(cat, "hazard")


def load_osm_cameras() -> list[SpeedCamera]:
  from pathlib import Path
  path = Path(__file__).resolve().parent.parent / "data" / "uae_speed_cameras.json"
  if not path.exists():
    return []
  try:
    data = json.loads(path.read_text(encoding="utf-8"))
  except Exception:
    return []
  out = []
  for c in data.get("cameras", []):
    out.append(SpeedCamera(float(c["lat"]), float(c["lon"]), limit_kph=float(c.get("limit_kph") or 0.0), source="osm"))
  return out


def _snapshot_to_dict(s: MapSnapshot) -> dict[str, Any]:
  return {
    "speed_limit_kph": s.speed_limit_kph,
    "traffic_speed_kph": s.traffic_speed_kph,
    "route_closed": s.route_closed,
    "confidence": s.confidence,
    "incidents": [i.__dict__ for i in s.incidents],
    "cameras": [c.__dict__ for c in s.cameras],
    "maneuvers": [m.__dict__ for m in s.maneuvers],
  }


def _snapshot_from_dict(d: dict[str, Any], source: str, now: float, stale: bool) -> MapSnapshot:
  snap = MapSnapshot(source=source, timestamp_s=now, stale=stale,
                     speed_limit_kph=float(d.get("speed_limit_kph") or 0.0),
                     traffic_speed_kph=float(d.get("traffic_speed_kph") or 0.0),
                     route_closed=bool(d.get("route_closed")),
                     confidence=float(d.get("confidence") or 0.4) * (0.5 if stale else 1.0))
  for i in d.get("incidents") or []:
    snap.incidents.append(Incident(**{k: i[k] for k in Incident.__dataclass_fields__ if k in i}))
  for c in d.get("cameras") or []:
    snap.cameras.append(SpeedCamera(**{k: c[k] for k in SpeedCamera.__dataclass_fields__ if k in c}))
  for m in d.get("maneuvers") or []:
    snap.maneuvers.append(Maneuver(**{k: m[k] for k in Maneuver.__dataclass_fields__ if k in m}))
  return snap
