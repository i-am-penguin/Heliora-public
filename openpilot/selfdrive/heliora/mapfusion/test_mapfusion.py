"""Unit tests for multi-source map fusion."""
from __future__ import annotations

import unittest

from openpilot.selfdrive.heliora.mapfusion.fusion import fuse_snapshots
from openpilot.selfdrive.heliora.mapfusion.schema import Incident, Maneuver, MapSnapshot, SpeedCamera
from openpilot.selfdrive.heliora.mapfusion.providers import decode_waze_fixture, GoogleProvider, parse_waze_deeplink

NOW = 1_000_000.0


class TestFusionVoting(unittest.TestCase):
  def test_agreement_raises_and_never_exceeds_lowest_limit(self):
    snaps = [
      MapSnapshot("tesla", NOW, speed_limit_kph=100, confidence=0.9),
      MapSnapshot("osm", NOW, speed_limit_kph=100, confidence=0.6),
      MapSnapshot("google", NOW, speed_limit_kph=120, confidence=0.8),
    ]
    fused = fuse_snapshots(snaps, NOW)
    self.assertEqual(fused.speed_limit_kph, 100)
    self.assertGreater(fused.speed_limit_confidence, 0.5)
    self.assertEqual(fused.v_cap_kph, 100)

  def test_conflicting_sources_take_conservative_limit(self):
    fused = fuse_snapshots([
      MapSnapshot("osm", NOW, speed_limit_kph=80, confidence=0.6),
      MapSnapshot("here", NOW, speed_limit_kph=60, confidence=0.7),
    ], NOW)
    self.assertEqual(fused.speed_limit_kph, 60)

  def test_stale_incident_dropped(self):
    old = MapSnapshot("waze", NOW - 900, confidence=0.8, incidents=[
      Incident("accident", 25.2, 55.3, 80.0, 0.8, "waze", age_s=900),
    ])
    fused = fuse_snapshots([old], NOW)
    self.assertEqual(fused.incidents, [])

  def test_camera_ahead_caps_speed(self):
    fused = fuse_snapshots([
      MapSnapshot("osm", NOW, speed_limit_kph=120, confidence=0.6, cameras=[
        SpeedCamera(25.2, 55.3, 120.0, 100.0, "osm", 0.7),
      ]),
    ], NOW)
    self.assertLessEqual(fused.v_cap_kph, 100)
    self.assertIn("camera", fused.advisory.lower())

  def test_closure_sets_reroute_advisory(self):
    fused = fuse_snapshots([
      MapSnapshot("tomtom", NOW, confidence=0.8, route_closed=True, incidents=[
        Incident("closure", 25.2, 55.3, 150.0, 0.8, "tomtom"),
      ]),
    ], NOW)
    self.assertTrue(fused.route_closed)
    self.assertIn("Closure", fused.advisory)

  def test_tesla_maneuver_wins(self):
    fused = fuse_snapshots([
      MapSnapshot("osm", NOW, confidence=0.5, maneuvers=[Maneuver(200, "turn", "left", "osm left")]),
      MapSnapshot("tesla", NOW, confidence=0.9, maneuvers=[Maneuver(80, "off ramp", "right", "tesla exit")]),
    ], NOW)
    self.assertIsNotNone(fused.next_maneuver)
    self.assertEqual(fused.next_maneuver.modifier if fused.next_maneuver is not None else "", "right")
    self.assertEqual(fused.lane_desire, "laneChangeRight")

  def test_offline_stale_cache_marks_offline(self):
    fused = fuse_snapshots([
      MapSnapshot("google", NOW, speed_limit_kph=80, confidence=0.4, stale=True),
    ], NOW)
    self.assertTrue(fused.offline)
    self.assertEqual(fused.speed_limit_kph, 80)

  def test_google_provider_without_key_is_inert(self):
    snap = GoogleProvider(params=None).fetch(25.2, 55.3, (25.1, 55.2), NOW)
    self.assertEqual(snap.confidence, 0.0)


class TestWazeOfficialParser(unittest.TestCase):
  def test_official_deeplink_import(self):
    dest = parse_waze_deeplink("https://waze.com/ul?ll=25.1972,55.2744&navigate=yes")
    self.assertEqual(dest, (25.1972, 55.2744))
    self.assertIsNone(parse_waze_deeplink("https://example.com/not-waze"))

  def test_parse_partner_json(self):
    data = {
      "alerts": [{"type": "ACCIDENT", "subtype": "ACCIDENT_MAJOR", "confidence": 8,
                  "location": {"x": 55.27, "y": 25.20}}],
      "jams": [{"speedKPH": 22}],
    }
    snap = decode_waze_fixture(data, 25.20, 55.27, NOW)
    self.assertTrue(any(i.kind == "accident" for i in snap.incidents))
    self.assertEqual(snap.traffic_speed_kph, 22)


if __name__ == "__main__":
  unittest.main()
