"""Unit tests for Tesla Fleet API / telemetry navigation."""
from __future__ import annotations

import base64
import unittest

from openpilot.selfdrive.heliora.mapfusion.fusion import fuse_snapshots
from openpilot.selfdrive.heliora.mapfusion.providers import TeslaFleetNavProvider
from openpilot.selfdrive.heliora.mapfusion.schema import Maneuver, MapSnapshot
from openpilot.selfdrive.heliora.offline_nav import UAEOfflineRouter
from openpilot.selfdrive.heliora.tesla_fleet_nav import (
  decode_route_line,
  encode_polyline,
  parse_telemetry_payload,
  parse_vehicle_data,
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
    self.assertEqual(fused.next_maneuver.instruction, snap.maneuvers[0].instruction)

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
    self.assertEqual(fused.next_maneuver.instruction, "osm fallback")
    self.assertNotIn("tesla_fleet", fused.sources_used)


if __name__ == "__main__":
  unittest.main()
