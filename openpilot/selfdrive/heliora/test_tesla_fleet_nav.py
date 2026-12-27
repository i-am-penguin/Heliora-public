"""Unit tests for Tesla Fleet API / telemetry navigation."""
from __future__ import annotations

import base64
import tempfile
import unittest
from pathlib import Path

from openpilot.selfdrive.heliora.mapfusion.cache import MapCache
from openpilot.selfdrive.heliora.mapfusion.fusion import fuse_snapshots
from openpilot.selfdrive.heliora.mapfusion.providers import TeslaFleetNavProvider
from openpilot.selfdrive.heliora.mapfusion.schema import Maneuver, MapSnapshot
from openpilot.selfdrive.heliora.offline_nav import UAEOfflineRouter
from openpilot.selfdrive.heliora.tesla_fleet_nav import (
  FleetBudget,
  decode_route_line,
  encode_polyline,
  expected_monthly_cost_usd,
  parse_telemetry_payload,
  parse_vehicle_data,
  recommended_telemetry_config,
)

NOW = 1_000_000.0
ROUTER = UAEOfflineRouter()


def _downtown_to_bay_points() -> list[tuple[float, float]]:
  plan = ROUTER.route(25.1972, 55.2744, 25.1860, 55.2630)
  return [(lat, lon) for lon, lat in plan.geometry]


class TestFleetFieldParse(unittest.TestCase):
  def test_vehicle_data_drive_state_fields(self):
    st = parse_vehicle_data({
      "response": {
        "drive_state": {
          "active_route_destination": "Dubai Marina",
          "active_route_latitude": 25.0805,
          "active_route_longitude": 55.1403,
          "active_route_minutes_to_arrival": 22.5,
          "active_route_miles_to_arrival": 12.1,
          "active_route_traffic_minutes_delay": 4.0,
        }
      }
    })
    self.assertTrue(st.active)
    self.assertEqual(st.destination_name, "Dubai Marina")
    self.assertAlmostEqual(st.dest_lat, 25.0805)
    self.assertAlmostEqual(st.minutes_to_arrival, 22.5)
    self.assertAlmostEqual(st.traffic_delay_min, 4.0)

  def test_telemetry_routeline_and_destination(self):
    pts = [(25.1972, 55.2744), (25.1900, 55.2700), (25.1860, 55.2630)]
    encoded = encode_polyline(pts, 6)
    route_line = base64.b64encode(encoded.encode("ascii")).decode("ascii")
    st = parse_telemetry_payload({
      "RouteLine": route_line,
      "DestinationName": "Business Bay",
      "DestinationLocation": {"latitude": 25.1860, "longitude": 55.2630},
      "MilesToArrival": 0.4,
      "MinutesToArrival": 3.0,
      "RouteTrafficMinutesDelay": 1.0,
      "RouteLastUpdated": "",
    })
    self.assertTrue(st.active)
    self.assertGreaterEqual(len(st.geometry), 3)
    self.assertEqual(st.destination_name, "Business Bay")
    decoded = decode_route_line(route_line)
    self.assertAlmostEqual(decoded[0][0], 25.1972, places=4)


class TestFleetProvider(unittest.TestCase):
  def test_routeline_is_primary_and_map_matched(self):
    pts = _downtown_to_bay_points()
    self.assertGreaterEqual(len(pts), 2)
    provider = TeslaFleetNavProvider(router=ROUTER, fixture={
      "active": True,
      "destination_name": "Business Bay",
      "dest_lat": 25.1860,
      "dest_lon": 55.2630,
      "geometry": pts,
      "route_line": "fixture",
    })
    snap = provider.fetch(25.1972, 55.2744, None, NOW)
    self.assertGreater(snap.confidence, 0.8)
    self.assertGreaterEqual(len(snap.geometry), 2)
    self.assertTrue(snap.maneuvers)
    self.assertEqual(snap.raw.get("route_source"), "RouteLine")
    fused = fuse_snapshots([
      snap,
      MapSnapshot("osm", NOW, confidence=0.5, maneuvers=[Maneuver(200, "turn", "left", "osm")]),
    ], NOW)
    self.assertEqual((fused.next_maneuver.instruction if fused.next_maneuver is not None else ""), snap.maneuvers[0].instruction)

  def test_destination_fallback_without_routeline(self):
    provider = TeslaFleetNavProvider(router=ROUTER, fixture={
      "active": True,
      "destination_name": "Business Bay",
      "dest_lat": 25.1860,
      "dest_lon": 55.2630,
      "geometry": [],
    })
    snap = provider.fetch(25.1972, 55.2744, None, NOW)
    self.assertEqual(snap.raw.get("route_source"), "destination_fallback")
    self.assertGreaterEqual(len(snap.geometry), 2)

  def test_route_change_updates_destination(self):
    provider = TeslaFleetNavProvider(router=ROUTER, fixture={
      "active": True,
      "dest_lat": 25.1860,
      "dest_lon": 55.2630,
      "geometry": _downtown_to_bay_points(),
    })
    first = provider.fetch(25.1972, 55.2744, None, NOW)
    provider.fixture = {
      "active": True,
      "dest_lat": 25.0805,
      "dest_lon": 55.1403,
      "destination_name": "Dubai Marina",
      "geometry": [],
    }
    second = provider.fetch(25.1972, 55.2744, None, NOW + 5.0)
    self.assertNotEqual(first.raw.get("dest_lat"), second.raw.get("dest_lat"))
    self.assertEqual(second.raw.get("destination_name"), "Dubai Marina")
    self.assertEqual(second.raw.get("route_source"), "destination_fallback")

  def test_expired_token_yields_no_fleet_route(self):
    provider = TeslaFleetNavProvider(router=ROUTER, fixture={"token_expired": True, "active": True})
    snap = provider.fetch(25.1972, 55.2744, None, NOW)
    self.assertEqual(snap.confidence, 0.0)
    self.assertTrue(snap.stale)
    fused = fuse_snapshots([
      snap,
      MapSnapshot("osm", NOW, confidence=0.55, maneuvers=[Maneuver(80, "turn", "right", "osm fallback")]),
    ], NOW)
    self.assertEqual((fused.next_maneuver.instruction if fused.next_maneuver is not None else ""), "osm fallback")
    self.assertNotIn("tesla_fleet", fused.sources_used)


class _FakeParams:
  def __init__(self):
    self.store = {
      "HelioraTeslaFleetNav": True,
      "HelioraTeslaFleetToken": "token",
      "HelioraTeslaFleetVin": "VINTEST",
      "HelioraTeslaFleetBudgetUSD": 10.0,
    }

  def get(self, key, return_default=False):
    return self.store.get(key)

  def put(self, key, value):
    self.store[key] = value

  def put_bool(self, key, value):
    self.store[key] = bool(value)


def _drive_payload(dest="Business Bay", lat=25.1860, lon=55.2630):
  return {
    "response": {
      "drive_state": {
        "active_route_destination": dest,
        "active_route_latitude": lat,
        "active_route_longitude": lon,
        "active_route_minutes_to_arrival": 8.0,
        "active_route_miles_to_arrival": 1.2,
        "active_route_traffic_minutes_delay": 0.0,
      }
    }
  }


class TestFleetOncePerRoute(unittest.TestCase):
  def _provider(self, fetch_impl, budget=None):
    tmp = Path(tempfile.mkdtemp()) / "fleet_cache.json"
    params = _FakeParams()
    return TeslaFleetNavProvider(
      params=params,
      cache=MapCache(path=tmp, ttl_s=9999.0),
      router=ROUTER,
      budget=budget or FleetBudget(params),
      vehicle_fetch=fetch_impl,
    ), params

  def test_one_vehicle_data_call_per_route(self):
    calls = {"n": 0}

    def fetch_impl(base, vin, token):
      calls["n"] += 1
      return _drive_payload()

    provider, _params = self._provider(fetch_impl)
    provider.note_vehicle_state(in_park=True)
    idle = provider.fetch(25.1972, 55.2744, None, NOW)
    self.assertEqual(calls["n"], 0)
    self.assertEqual(idle.confidence, 0.0)
    provider.note_vehicle_state(in_park=False)
    first = provider.fetch(25.1972, 55.2744, None, NOW + 1)
    self.assertEqual(calls["n"], 1)
    self.assertEqual(first.raw.get("destination_name"), "Business Bay")
    for i in range(5):
      provider.note_vehicle_state(in_park=False)
      again = provider.fetch(25.1972, 55.2744, None, NOW + 10 + i)
      self.assertEqual(again.raw.get("destination_name"), "Business Bay")
    self.assertEqual(calls["n"], 1)
    self.assertEqual(provider.vehicle_data_calls, 1)

  def test_refresh_fetches_again(self):
    calls = {"n": 0}

    def fetch_impl(base, vin, token):
      calls["n"] += 1
      return _drive_payload()

    provider, _params = self._provider(fetch_impl)
    provider.note_vehicle_state(in_park=False)
    provider.fetch(25.1972, 55.2744, None, NOW)
    provider.note_vehicle_state(in_park=False, refresh=True)
    provider.fetch(25.1972, 55.2744, None, NOW + 2)
    self.assertEqual(calls["n"], 2)

  def test_budget_hard_stop_falls_back(self):
    calls = {"n": 0}

    def fetch_impl(base, vin, token):
      calls["n"] += 1
      return _drive_payload()

    params = _FakeParams()
    budget = FleetBudget(params, budget_usd=10.0)
    budget.data_requests = 5000  # $10.00 already spent
    provider, _ = self._provider(fetch_impl, budget=budget)
    provider.note_vehicle_state(in_park=False)
    snap = provider.fetch(25.1972, 55.2744, None, NOW)
    self.assertEqual(calls["n"], 0)
    self.assertEqual(snap.confidence, 0.0)
    self.assertTrue(snap.raw.get("budget_blocked"))
    fused = fuse_snapshots([
      snap,
      MapSnapshot("osm", NOW, confidence=0.55, maneuvers=[Maneuver(80, "turn", "right", "osm fallback")]),
    ], NOW)
    self.assertEqual((fused.next_maneuver.instruction if fused.next_maneuver is not None else ""), "osm fallback")

  def test_monthly_cost_four_routes_per_day(self):
    tel = expected_monthly_cost_usd(routes_per_day=4, days=30, telemetry=True)
    poll = expected_monthly_cost_usd(routes_per_day=4, days=30, telemetry=False)
    self.assertLess(tel["usd"], 0.01)
    self.assertAlmostEqual(poll["usd"], 120 / 500)
    self.assertLess(poll["usd"], 10.0)
    cfg = recommended_telemetry_config()
    self.assertEqual(set(cfg["fields"]), {"RouteLine", "DestinationLocation", "DestinationName"})
    self.assertEqual(cfg["fields"]["RouteLine"]["interval_seconds"], 21600)


if __name__ == "__main__":
  unittest.main()
