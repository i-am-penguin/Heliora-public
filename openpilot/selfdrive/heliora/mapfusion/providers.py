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
from openpilot.selfdrive.heliora.route_progress import RouteFollower, upcoming_maneuvers
from openpilot.selfdrive.heliora.tesla_fleet_nav import (
  FLEET_API_EU,
  TELEMETRY_ROUTE_FIELDS,
  FleetBudget,
  fetch_vehicle_drive_state,
  is_asleep,
  is_unauthorized,
  map_match_route,
  parse_telemetry_payload,
  parse_vehicle_data,
  refresh_access_token,
  route_to_destination,
)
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


class TeslaFleetNavProvider(MapProvider):
  """Primary Tesla screen route via Fleet API / telemetry relay. No Chassis CAN.

  Fetches once per route. After that the cached RouteLine / destination is reused
  and other map sources cover the rest of the drive.
  """
  name = "tesla_fleet"

  def __init__(self, params=None, cache: MapCache | None = None, router: UAEOfflineRouter | None = None,
               fixture: dict | None = None, budget: FleetBudget | None = None,
               vehicle_fetch=None, relay_fetch=None):
    self.params = params
    self.cache = cache or MapCache(ttl_s=6 * 3600.0)
    self.router = router if router is not None else UAEOfflineRouter()
    self.follower = RouteFollower(self.router)
    self.fixture = fixture
    self.budget = budget or FleetBudget(params)
    self.vehicle_fetch = vehicle_fetch or fetch_vehicle_drive_state
    self.relay_fetch = relay_fetch
    self.last_dest: tuple[float, float] | None = None
    self._cached_state: dict | None = None
    self._in_park = True
    self._drive_started = False
    self._refresh_requested = False
    self.vehicle_data_calls = 0
    self.relay_reads = 0

  def note_vehicle_state(self, *, in_park: bool, refresh: bool = False) -> None:
    left_park = self._in_park and not in_park
    self._in_park = bool(in_park)
    if left_park or (not in_park and not self._drive_started and self._cached_state is None):
      self._drive_started = True
    if refresh:
      self._refresh_requested = True

  def fetch(self, lat: float, lon: float, dest: tuple[float, float] | None, now: float) -> MapSnapshot:
    snap = MapSnapshot(source=self.name, timestamp_s=now, confidence=0.92)
    if self.fixture is not None:
      return self._from_state_dict(self.fixture, lat, lon, now)
    enabled = True
    if self.params is not None:
      try:
        raw = self.params.get("HelioraTeslaFleetNav", return_default=True)
        enabled = bool(raw) if not isinstance(raw, str) else raw not in ("", "0")
      except Exception:
        enabled = False
    if not enabled:
      snap.confidence = 0.0
      return snap

    token = _key(self.params, "HelioraTeslaFleetToken", "HELIORA_TESLA_FLEET_TOKEN")
    vin = _key(self.params, "HelioraTeslaFleetVin", "HELIORA_TESLA_FLEET_VIN")
    relay = _key(self.params, "HelioraTeslaFleetRelayUrl", "HELIORA_TESLA_FLEET_RELAY_URL")
    base = _key(self.params, "HelioraTeslaFleetAudience", "HELIORA_TESLA_FLEET_AUDIENCE") or FLEET_API_EU

    cached = self._cached_state
    if cached is None:
      cached, _stale = self.cache.get_stale_ok("tesla_fleet")
      if cached:
        self._cached_state = cached

    dest_changed = False
    if relay:
      relay_state = self._read_relay(relay)
      if relay_state is not None:
        dest_changed = self._destination_changed(cached, relay_state)
        if dest_changed or cached is None:
          if not self.budget.allows(signals=len(TELEMETRY_ROUTE_FIELDS)):
            return self._budget_fallback(lat, lon, now, cached)
          if dest_changed or cached is None:
            self.budget.add(signals=len(TELEMETRY_ROUTE_FIELDS) if dest_changed or cached is None else 0)
          cached = _fleet_state_to_dict(relay_state)
          self._store_route(cached)
          self._drive_started = False
          self._refresh_requested = False
          return self._from_state_dict(cached, lat, lon, now)

    need_vehicle = self._drive_started or self._refresh_requested
    if need_vehicle and token and vin:
      if not self.budget.allows(data_requests=1):
        self._drive_started = False
        self._refresh_requested = False
        return self._budget_fallback(lat, lon, now, cached)
      state = self._fetch_vehicle_once(base, vin, token)
      self._drive_started = False
      self._refresh_requested = False
      if state is None:
        if cached:
          return self._from_state_dict(cached, lat, lon, now, stale=True)
        snap.confidence = 0.0
        snap.stale = True
        return snap
      cached = _fleet_state_to_dict(state)
      self._store_route(cached)
      return self._from_state_dict(cached, lat, lon, now)

    if cached:
      return self._from_state_dict(cached, lat, lon, now)
    snap.confidence = 0.0
    return snap

  def _read_relay(self, relay: str):
    try:
      if self.relay_fetch is not None:
        payload = self.relay_fetch(relay)
      else:
        from openpilot.selfdrive.heliora.tesla_fleet_nav import http_json
        payload = http_json(relay)
      self.relay_reads += 1
      return parse_telemetry_payload(payload)
    except Exception:
      return None

  def _destination_changed(self, cached: dict | None, state) -> bool:
    if not cached:
      return bool(state.active)
    old_name = str(cached.get("destination_name") or "")
    old_lat = float(cached.get("dest_lat") or 0.0)
    old_lon = float(cached.get("dest_lon") or 0.0)
    if state.destination_name and state.destination_name != old_name:
      return True
    if abs(state.dest_lat) > 0.1 and (abs(state.dest_lat - old_lat) > 1e-4 or abs(state.dest_lon - old_lon) > 1e-4):
      return True
    if state.route_line and state.route_line != str(cached.get("route_line") or ""):
      return True
    return False

  def _fetch_vehicle_once(self, base: str, vin: str, token: str):
    try:
      payload = self.vehicle_fetch(base, vin, token)
      self.vehicle_data_calls += 1
      self.budget.add(data_requests=1)
      return parse_vehicle_data(payload)
    except Exception as exc:
      if is_asleep(exc):
        return None  # never wake
      if is_unauthorized(exc) and self._try_refresh():
        try:
          token = _key(self.params, "HelioraTeslaFleetToken", "HELIORA_TESLA_FLEET_TOKEN")
          payload = self.vehicle_fetch(base, vin, token)
          self.vehicle_data_calls += 1
          self.budget.add(data_requests=1)
          return parse_vehicle_data(payload)
        except Exception:
          return None
      return None

  def _store_route(self, data: dict) -> None:
    self._cached_state = data
    self.cache.put("tesla_fleet", data)

  def _budget_fallback(self, lat: float, lon: float, now: float, cached: dict | None) -> MapSnapshot:
    if cached:
      snap = self._from_state_dict(cached, lat, lon, now, stale=True)
      snap.raw["budget_blocked"] = True
      return snap
    snap = MapSnapshot(source=self.name, timestamp_s=now, confidence=0.0, stale=True)
    snap.raw = {"budget_blocked": True}
    return snap

  def _try_refresh(self) -> bool:
    refresh = _key(self.params, "HelioraTeslaFleetRefresh", "HELIORA_TESLA_FLEET_REFRESH")
    client_id = _key(self.params, "HelioraTeslaFleetClientId", "HELIORA_TESLA_FLEET_CLIENT_ID")
    secret = _key(self.params, "HelioraTeslaFleetClientSecret", "HELIORA_TESLA_FLEET_CLIENT_SECRET")
    if not refresh or not client_id:
      return False
    try:
      tok = refresh_access_token(refresh, client_id, secret)
      access = str(tok.get("access_token") or "")
      new_refresh = str(tok.get("refresh_token") or refresh)
      if not access:
        return False
      if self.params is not None:
        self.params.put("HelioraTeslaFleetToken", access)
        self.params.put("HelioraTeslaFleetRefresh", new_refresh)
      return True
    except Exception:
      return False

  def _from_state_dict(self, data: dict, lat: float, lon: float, now: float, stale: bool = False) -> MapSnapshot:
    from openpilot.selfdrive.heliora.tesla_fleet_nav import FleetNavState
    st = FleetNavState(
      active=bool(data.get("active")),
      destination_name=str(data.get("destination_name") or ""),
      dest_lat=float(data.get("dest_lat") or 0.0),
      dest_lon=float(data.get("dest_lon") or 0.0),
      minutes_to_arrival=float(data.get("minutes_to_arrival") or 0.0),
      miles_to_arrival=float(data.get("miles_to_arrival") or 0.0),
      traffic_delay_min=float(data.get("traffic_delay_min") or 0.0),
      route_line=str(data.get("route_line") or ""),
      geometry=[tuple(p) for p in (data.get("geometry") or [])],
      source=str(data.get("source") or "fixture"),
      token_expired=bool(data.get("token_expired")),
      stale=stale or bool(data.get("stale")),
    )
    if st.token_expired:
      snap = MapSnapshot(source=self.name, timestamp_s=now, confidence=0.0, stale=True)
      snap.raw = {"token_expired": True}
      return snap
    return self._state_to_snap(st, lat, lon, now, stale=st.stale)

  def _state_to_snap(self, state, lat: float, lon: float, now: float, stale: bool) -> MapSnapshot:
    snap = MapSnapshot(source=self.name, timestamp_s=now, confidence=0.92 if not stale else 0.4, stale=stale)
    if not state.active:
      snap.confidence = 0.0
      return snap
    if abs(state.dest_lat) > 0.1 and abs(state.dest_lon) > 0.1:
      self.last_dest = (state.dest_lat, state.dest_lon)
    geom: list[tuple[float, float]] = []
    maneuvers: list[Maneuver] = []
    if state.geometry:
      geom, maneuvers = map_match_route(self.router, state.geometry, lat, lon)
      snap.raw["route_source"] = "RouteLine"
    elif self.last_dest is not None:
      geom, maneuvers = route_to_destination(self.follower, lat, lon, self.last_dest[0], self.last_dest[1])
      snap.raw["route_source"] = "destination_fallback"
    snap.geometry = geom
    snap.maneuvers = maneuvers
    snap.raw.update({
      "destination_name": state.destination_name,
      "dest_lat": state.dest_lat,
      "dest_lon": state.dest_lon,
      "minutes_to_arrival": state.minutes_to_arrival,
      "miles_to_arrival": state.miles_to_arrival,
      "traffic_delay_min": state.traffic_delay_min,
    })
    if self.params is not None and self.last_dest is not None:
      try:
        self.params.put("HelioraTeslaFleetDestLat", float(self.last_dest[0]))
        self.params.put("HelioraTeslaFleetDestLon", float(self.last_dest[1]))
        self.params.put("HelioraTeslaFleetDestName", state.destination_name)
        self.params.put_bool("HelioraTeslaFleetActive", True)
      except Exception:
        pass
    return snap


def _fleet_state_to_dict(state) -> dict:
  return {
    "active": state.active,
    "destination_name": state.destination_name,
    "dest_lat": state.dest_lat,
    "dest_lon": state.dest_lon,
    "minutes_to_arrival": state.minutes_to_arrival,
    "miles_to_arrival": state.miles_to_arrival,
    "traffic_delay_min": state.traffic_delay_min,
    "route_line": state.route_line,
    "geometry": state.geometry,
    "source": state.source,
    "token_expired": state.token_expired,
    "stale": state.stale,
  }


class OsmProvider(MapProvider):
  name = "osm"

  def __init__(self, cameras: list[SpeedCamera] | None = None, router: UAEOfflineRouter | None = None):
    self.router = router if router is not None else UAEOfflineRouter()
    self.follower = RouteFollower(self.router)
    self.cameras = cameras if cameras is not None else load_osm_cameras()

  def fetch(self, lat: float, lon: float, dest: tuple[float, float] | None, now: float) -> MapSnapshot:
    snap = MapSnapshot(source=self.name, timestamp_s=now, confidence=0.55)
    if dest is not None:
      plan = self.follower.route(lat, lon, dest[0], dest[1])
      if plan.valid:
        snap.geometry = plan.geometry
        snap.maneuvers = upcoming_maneuvers(plan, lat, lon)[:8]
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
  if "closure" in t or "closed" in t:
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
