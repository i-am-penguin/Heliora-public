"""Tesla Fleet API / Fleet Telemetry navigation for Heliora.

Chassis CAN 0x238 is out of the stock comma harness. The official path with
no new cables is Fleet API vehicle_data drive_state plus Fleet Telemetry
RouteLine (firmware 2024.26+). Tokens come from params only.
"""
from __future__ import annotations

import base64
import datetime as dt
import itertools
import json
import math
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from typing import Any

from openpilot.selfdrive.heliora.mapfusion.schema import Maneuver
from openpilot.selfdrive.heliora.offline_nav import UAEOfflineRouter
from openpilot.selfdrive.heliora.route_progress import RouteFollower, RouteLine, upcoming_maneuvers
from openpilot.selfdrive.heliora.uae_osm import haversine_m

FLEET_AUTH_TOKEN_URL = "https://fleet-auth.prd.vn.cloud.tesla.com/oauth2/v3/token"
FLEET_API_EU = "https://fleet-api.prd.eu.vn.cloud.tesla.com"
FLEET_API_NA = "https://fleet-api.prd.na.vn.cloud.tesla.com"
HTTP_TIMEOUT_S = 6.0
POLYLINE_PRECISION = 6
MAX_MATCH_OFFSET_M = 50.0  # a graph node further from the RouteLine is on another road

# Tesla published pricing (developer.tesla.com billing-and-limits / home).
DATA_REQUESTS_PER_USD = 500.0
STREAMING_SIGNALS_PER_USD = 150_000.0
COMMANDS_PER_USD = 1000.0
WAKES_PER_USD = 50.0
DEFAULT_BUDGET_USD = 10.0
# Longest commonly documented Fleet Telemetry interval; fields still emit on change.
TELEMETRY_INTERVAL_S = 21600
TELEMETRY_ROUTE_FIELDS = ("RouteLine", "DestinationLocation", "DestinationName")


@dataclass
class FleetNavState:
  active: bool = False
  destination_name: str = ""
  dest_lat: float = 0.0
  dest_lon: float = 0.0
  minutes_to_arrival: float = 0.0
  miles_to_arrival: float = 0.0
  traffic_delay_min: float = 0.0
  route_line: str = ""
  route_last_updated: str = ""
  geometry: list[tuple[float, float]] = field(default_factory=list)  # lat, lon
  source: str = ""
  token_expired: bool = False
  stale: bool = False


def _finite(val: Any) -> float | None:
  if val is None or val == "" or val == "Invalid":
    return None
  if isinstance(val, dict) and val.get("invalid"):
    return None
  try:
    f = float(val)
  except (TypeError, ValueError):
    return None
  return f if math.isfinite(f) else None


def _text(val: Any) -> str:
  if val is None or val == "Invalid":
    return ""
  if isinstance(val, dict):
    if val.get("invalid"):
      return ""
    return str(val.get("value") or val.get("stringValue") or "")
  return str(val)


def decode_polyline(encoded: str, precision: int = POLYLINE_PRECISION) -> list[tuple[float, float]]:
  """Google polyline decode. Returns (lat, lon)."""
  if not encoded:
    return []
  coords: list[tuple[float, float]] = []
  index = 0
  lat = 0
  lon = 0
  factor = 10 ** precision
  length = len(encoded)
  while index < length:
    for coord_i in range(2):
      result = 0
      shift = 0
      while True:
        if index >= length:
          return coords
        b = ord(encoded[index]) - 63
        index += 1
        result |= (b & 0x1F) << shift
        shift += 5
        if b < 0x20:
          break
      delta = ~(result >> 1) if result & 1 else (result >> 1)
      if coord_i == 0:
        lat += delta
      else:
        lon += delta
    coords.append((lat / factor, lon / factor))
  return coords


def encode_polyline(points: list[tuple[float, float]], precision: int = POLYLINE_PRECISION) -> str:
  factor = 10 ** precision
  last_lat = 0
  last_lon = 0
  out: list[str] = []

  def _enc(value: int) -> None:
    value = ~(value << 1) if value < 0 else (value << 1)
    while value >= 0x20:
      out.append(chr((0x20 | (value & 0x1F)) + 63))
      value >>= 5
    out.append(chr(value + 63))

  for lat, lon in points:
    ilat = int(round(lat * factor))
    ilon = int(round(lon * factor))
    _enc(ilat - last_lat)
    _enc(ilon - last_lon)
    last_lat, last_lon = ilat, ilon
  return "".join(out)


def decode_route_line(route_line: str) -> list[tuple[float, float]]:
  """Tesla RouteLine: base64 of a precision-6 Google polyline, or the polyline itself."""
  raw = (route_line or "").strip()
  if not raw:
    return []
  candidates = [raw]
  try:
    decoded = base64.b64decode(raw, validate=False)
    text = decoded.decode("ascii", errors="ignore").strip()
    if text:
      candidates.insert(0, text)
  except Exception:
    pass
  for cand in candidates:
    pts = decode_polyline(cand, POLYLINE_PRECISION)
    if len(pts) >= 2 and all(abs(p[0]) <= 90.0 and abs(p[1]) <= 180.0 for p in pts[:4]):
      return pts
    pts5 = decode_polyline(cand, 5)
    if len(pts5) >= 2 and all(abs(p[0]) <= 90.0 and abs(p[1]) <= 180.0 for p in pts5[:4]):
      return pts5
  return []


def parse_vehicle_data(payload: dict[str, Any]) -> FleetNavState:
  """Parse Fleet API vehicle_data drive_state active_route_* fields."""
  st = FleetNavState(source="vehicle_data")
  resp = payload.get("response", payload)
  drive = resp.get("drive_state") or {}
  loc = resp.get("location_data") or {}
  name = _text(drive.get("active_route_destination"))
  lat = _finite(drive.get("active_route_latitude"))
  lon = _finite(drive.get("active_route_longitude"))
  if lat is None:
    lat = _finite(loc.get("active_route_latitude"))
  if lon is None:
    lon = _finite(loc.get("active_route_longitude"))
  st.destination_name = name
  st.dest_lat = lat or 0.0
  st.dest_lon = lon or 0.0
  st.minutes_to_arrival = _finite(drive.get("active_route_minutes_to_arrival")) or 0.0
  st.miles_to_arrival = _finite(drive.get("active_route_miles_to_arrival")) or 0.0
  st.traffic_delay_min = _finite(drive.get("active_route_traffic_minutes_delay")) or 0.0
  st.active = bool(name) or (abs(st.dest_lat) > 0.1 and abs(st.dest_lon) > 0.1)
  return st


def _loc_pair(val: Any) -> tuple[float, float] | None:
  if not isinstance(val, dict) or val.get("invalid"):
    return None
  lat = _finite(val.get("latitude") or val.get("lat"))
  lon = _finite(val.get("longitude") or val.get("lon") or val.get("lng"))
  if lat is None or lon is None:
    return None
  return lat, lon


def parse_telemetry_payload(payload: dict[str, Any]) -> FleetNavState:
  """Parse Fleet Telemetry JSON (relay). Field names match Tesla available-data docs."""
  st = FleetNavState(source="telemetry")
  data = payload.get("data") or payload.get("fields") or payload
  dest = _loc_pair(data.get("DestinationLocation") or data.get("destinationLocation"))
  if dest:
    st.dest_lat, st.dest_lon = dest
  st.destination_name = _text(data.get("DestinationName") or data.get("destinationName"))
  st.miles_to_arrival = _finite(data.get("MilesToArrival") or data.get("milesToArrival")) or 0.0
  st.minutes_to_arrival = _finite(data.get("MinutesToArrival") or data.get("minutesToArrival")) or 0.0
  st.traffic_delay_min = _finite(data.get("RouteTrafficMinutesDelay") or data.get("routeTrafficMinutesDelay")) or 0.0
  st.route_last_updated = _text(data.get("RouteLastUpdated") or data.get("routeLastUpdated"))
  st.route_line = _text(data.get("RouteLine") or data.get("routeLine"))
  if st.route_line:
    st.geometry = decode_route_line(st.route_line)
  st.active = bool(st.destination_name) or bool(st.geometry) or (abs(st.dest_lat) > 0.1 and abs(st.dest_lon) > 0.1)
  return st


def map_match_route(
  router: UAEOfflineRouter, points: list[tuple[float, float]], lat: float | None = None, lon: float | None = None,
) -> tuple[list[tuple[float, float]], list[Maneuver]]:
  """Snap a (lat, lon) RouteLine onto the UAE graph and emit the maneuvers ahead of the car, or of the line's start.

  Returned geometry is (lon, lat), as in every MapSnapshot.
  """
  if len(points) < 2:
    return [], []
  sampled: list[tuple[float, float]] = [points[0]]
  for pt in points[1:]:
    if haversine_m(sampled[-1][0], sampled[-1][1], pt[0], pt[1]) >= 35.0:
      sampled.append(pt)
  if sampled[-1] != points[-1]:
    sampled.append(points[-1])

  node_ids: list[str] = []
  for pt_lat, pt_lon in sampled:
    node = router.nearest(pt_lat, pt_lon)
    if node is None:
      continue
    if not node_ids or node_ids[-1] != node.id:
      node_ids.append(node.id)

  line = RouteLine([(pt_lon, pt_lat) for pt_lat, pt_lon in points])
  car_m = 0.0 if lat is None or lon is None else line.project(lon, lat)[0]
  geometry: list[tuple[float, float]] = []
  maneuvers: list[Maneuver] = []
  if len(node_ids) < 2:
    geometry = list(line.path)
  for a, b in itertools.pairwise(node_ids):
    na, nb = router.nodes[a], router.nodes[b]
    plan = router.route(na.lat, na.lon, nb.lat, nb.lon)
    if plan.valid:
      if geometry and plan.geometry:
        geometry.extend(plan.geometry[1:])
      else:
        geometry.extend(plan.geometry)
      for step in plan.steps:
        if step.maneuver_type in ("turn", "fork", "off ramp", "roundabout") or step.maneuver_modifier in ("left", "right"):
          # The matched legs can overlap or detour, so measure along the RouteLine the car is driving.
          along_m, off_m = line.project(step.lon, step.lat)
          if off_m <= MAX_MATCH_OFFSET_M and along_m >= car_m:
            maneuvers.append(Maneuver(along_m - car_m, step.maneuver_type, step.maneuver_modifier, step.instruction))
    else:
      geometry.append((nb.lon, nb.lat))
  maneuvers.sort(key=lambda m: m.distance_m)
  if not maneuvers:
    maneuvers = _maneuvers_from_geometry(points, lat, lon)
  if not maneuvers:
    # A straight RouteLine is still the primary route. Without a maneuver,
    # fusion falls through to the offline map.
    maneuvers = [Maneuver(max(0.0, line.length - car_m), "continue", "straight", "Continue on Tesla route")]
  return geometry, maneuvers[:8]


def route_to_destination(
  router: UAEOfflineRouter | RouteFollower, lat: float, lon: float, dest_lat: float, dest_lon: float,
) -> tuple[list[tuple[float, float]], list[Maneuver]]:
  plan = router.route(lat, lon, dest_lat, dest_lon)
  if not plan.valid:
    return [], []
  return plan.geometry, upcoming_maneuvers(plan, lat, lon)[:8]


def next_maneuver_along(points_latlon: list[tuple[float, float]], lat: float, lon: float) -> Maneuver | None:
  mans = _maneuvers_from_geometry(points_latlon, lat, lon)
  return mans[0] if mans else None


def _maneuvers_from_geometry(points: list[tuple[float, float]], lat: float | None = None, lon: float | None = None) -> list[Maneuver]:
  """Corners of a (lat, lon) line ahead of the car, each with its distance from the car."""
  if len(points) < 3:
    return []
  line = RouteLine([(pt_lon, pt_lat) for pt_lat, pt_lon in points])
  car_m = 0.0 if lat is None or lon is None else line.project(lon, lat)[0]
  out: list[Maneuver] = []
  prev_bearing = None
  for i, (a, b) in enumerate(itertools.pairwise(points)):
    bearing = _bearing(a[0], a[1], b[0], b[1])
    ahead_m = float(line.distance[i]) - car_m
    if prev_bearing is not None and ahead_m >= 0.0:
      delta = (bearing - prev_bearing + 540.0) % 360.0 - 180.0
      if abs(delta) > 40.0:
        mod = "right" if delta > 0.0 else "left"
        out.append(Maneuver(ahead_m, "turn", mod, f"Tesla route turn {mod}"))
        if len(out) >= 6:
          break
    prev_bearing = bearing
  return out


def _bearing(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
  p1, p2 = math.radians(lat1), math.radians(lat2)
  dl = math.radians(lon2 - lon1)
  y = math.sin(dl) * math.cos(p2)
  x = math.cos(p1) * math.sin(p2) - math.sin(p1) * math.cos(p2) * math.cos(dl)
  return (math.degrees(math.atan2(y, x)) + 360.0) % 360.0


def http_json(url: str, *, data: bytes | None = None, headers: dict[str, str] | None = None, method: str | None = None) -> Any:
  req = urllib.request.Request(url, data=data, headers=headers or {}, method=method or ("POST" if data else "GET"))
  with urllib.request.urlopen(req, timeout=HTTP_TIMEOUT_S) as resp:
    return json.loads(resp.read().decode("utf-8"))


def refresh_access_token(refresh_token: str, client_id: str, client_secret: str = "") -> dict[str, Any]:
  body = {
    "grant_type": "refresh_token",
    "client_id": client_id,
    "refresh_token": refresh_token,
  }
  if client_secret:
    body["client_secret"] = client_secret
  data = urllib.parse.urlencode(body).encode()
  return http_json(
    FLEET_AUTH_TOKEN_URL,
    data=data,
    headers={"Content-Type": "application/x-www-form-urlencoded"},
  )


def fetch_vehicle_drive_state(base_url: str, vin: str, token: str) -> dict[str, Any]:
  endpoints = urllib.parse.quote("drive_state;location_data")
  url = f"{base_url.rstrip('/')}/api/1/vehicles/{urllib.parse.quote(vin)}/vehicle_data?endpoints={endpoints}"
  return http_json(url, headers={"Authorization": f"Bearer {token}"})


def is_unauthorized(exc: Exception) -> bool:
  if isinstance(exc, urllib.error.HTTPError) and exc.code in (401, 403):
    return True
  return False


def is_asleep(exc: Exception) -> bool:
  return isinstance(exc, urllib.error.HTTPError) and exc.code in (408, 404)


def estimate_fleet_cost_usd(*, data_requests: int = 0, signals: int = 0, commands: int = 0, wakes: int = 0) -> float:
  return (
    float(data_requests) / DATA_REQUESTS_PER_USD
    + float(signals) / STREAMING_SIGNALS_PER_USD
    + float(commands) / COMMANDS_PER_USD
    + float(wakes) / WAKES_PER_USD
  )


def recommended_telemetry_config(hostname: str = "relay.example") -> dict[str, Any]:
  """Minimal on-change Fleet Telemetry config: only the three route fields."""
  fields = {name: {"interval_seconds": TELEMETRY_INTERVAL_S} for name in TELEMETRY_ROUTE_FIELDS}
  return {"hostname": hostname, "port": 443, "fields": fields}


class FleetBudget:
  """Monthly billable-event counter. Hard-stops before HelioraTeslaFleetBudgetUSD."""

  def __init__(self, params=None, budget_usd: float = DEFAULT_BUDGET_USD, month: str | None = None):
    self.params = params
    self.budget_usd = float(budget_usd)
    self.month = month or _utc_month()
    self.data_requests = 0
    self.signals = 0
    self.commands = 0
    self.wakes = 0
    self._load()

  def _load(self) -> None:
    if self.params is None:
      return
    try:
      stored = self.params.get("HelioraTeslaFleetBudgetMonth", return_default=True)
      stored_s = stored.decode() if isinstance(stored, (bytes, bytearray)) else str(stored or "")
      if stored_s and stored_s != self.month:
        self._persist(reset=True)
        return
      self.data_requests = int(self.params.get("HelioraTeslaFleetDataRequests", return_default=True) or 0)
      self.signals = int(self.params.get("HelioraTeslaFleetSignals", return_default=True) or 0)
      self.commands = int(self.params.get("HelioraTeslaFleetCommands", return_default=True) or 0)
      budget = self.params.get("HelioraTeslaFleetBudgetUSD", return_default=True)
      if budget is not None:
        self.budget_usd = float(budget)
    except Exception:
      pass

  def spent_usd(self) -> float:
    return estimate_fleet_cost_usd(
      data_requests=self.data_requests, signals=self.signals, commands=self.commands, wakes=self.wakes,
    )

  def allows(self, *, data_requests: int = 0, signals: int = 0, commands: int = 0, wakes: int = 0) -> bool:
    projected = estimate_fleet_cost_usd(
      data_requests=self.data_requests + data_requests,
      signals=self.signals + signals,
      commands=self.commands + commands,
      wakes=self.wakes + wakes,
    )
    return projected < self.budget_usd - 1e-12

  def add(self, *, data_requests: int = 0, signals: int = 0, commands: int = 0, wakes: int = 0) -> None:
    self.data_requests += data_requests
    self.signals += signals
    self.commands += commands
    self.wakes += wakes
    self._persist()

  def _persist(self, reset: bool = False) -> None:
    if reset:
      self.data_requests = self.signals = self.commands = self.wakes = 0
    if self.params is None:
      return
    try:
      self.params.put("HelioraTeslaFleetBudgetMonth", self.month)
      self.params.put("HelioraTeslaFleetDataRequests", int(self.data_requests))
      self.params.put("HelioraTeslaFleetSignals", int(self.signals))
      self.params.put("HelioraTeslaFleetCommands", int(self.commands))
      self.params.put("HelioraTeslaFleetSpendUSD", float(round(self.spent_usd(), 4)))
      self.params.put_bool("HelioraTeslaFleetBudgetBlocked", not self.allows())
    except Exception:
      pass


def _utc_month() -> str:
  return dt.datetime.now(dt.UTC).strftime("%Y-%m")


def expected_monthly_cost_usd(*, routes_per_day: float = 4.0, days: int = 30, telemetry: bool = True,
                              refreshes_per_day: float = 0.0) -> dict[str, float]:
  routes = routes_per_day * days
  refreshes = refreshes_per_day * days
  if telemetry:
    signals = routes * len(TELEMETRY_ROUTE_FIELDS)
    cost = estimate_fleet_cost_usd(signals=int(signals))
    return {"routes": routes, "signals": signals, "data_requests": 0.0, "usd": cost}
  data = routes + refreshes
  cost = estimate_fleet_cost_usd(data_requests=int(data))
  return {"routes": routes, "signals": 0.0, "data_requests": data, "usd": cost}
