"""Map fusion must report the distance from the car to a maneuver, not the length of a road segment.

All geometry is synthetic: a one-way road north from START, then a corner.
"""
from __future__ import annotations

import base64
import itertools
import math
import time
import unittest
from types import SimpleNamespace

from openpilot.selfdrive.heliora.fsd_runtime import FSDRuntime
from openpilot.selfdrive.heliora.mapfusion.fusion import MapFusionEngine
from openpilot.selfdrive.heliora.mapfusion.providers import OsmProvider, TeslaFleetNavProvider
from openpilot.selfdrive.heliora.offline_nav import UAEOfflineRouter
from openpilot.selfdrive.heliora.tesla_fleet_nav import encode_polyline, next_maneuver_along, parse_telemetry_payload

NOW = 1_000_000.0
START = (25.0, 55.0)
M_PER_DEG = 111195.0
TOL_M = 5.0

# start --2000 m north--> mid --300 m north--> corner --20 km east--> end
TO_MID_M, TO_CORNER_M, AFTER_CORNER_M = 2000.0, 300.0, 20000.0
CORNER_M = TO_MID_M + TO_CORNER_M


def at(north_m: float, east_m: float = 0.0) -> tuple[float, float]:
  """(lat, lon) of a spot relative to START."""
  return START[0] + north_m / M_PER_DEG, START[1] + east_m / (M_PER_DEG * math.cos(math.radians(START[0])))


def corner_router() -> UAEOfflineRouter:
  spots = {"start": at(0.0), "mid": at(TO_MID_M), "corner": at(CORNER_M), "end": at(CORNER_M, AFTER_CORNER_M)}
  return UAEOfflineRouter({
    "nodes": [{"id": k, "lat": lat, "lon": lon} for k, (lat, lon) in spots.items()],
    "edges": [
      {"from": "start", "to": "mid", "distance_m": TO_MID_M, "bearing": 0.1, "bidirectional": False},
      {"from": "mid", "to": "corner", "distance_m": TO_CORNER_M, "bearing": 0.1, "bidirectional": False},
      {"from": "corner", "to": "end", "distance_m": AFTER_CORNER_M, "bearing": 90.0},
    ],
  })


DEST = at(CORNER_M, AFTER_CORNER_M)


class TestRouterManeuverDistance(unittest.TestCase):
  def _next(self, provider, north_m: float, east_m: float = 0.0):
    fused = MapFusionEngine([provider]).update(*at(north_m, east_m), DEST, NOW)
    self.assertIsNotNone(fused.next_maneuver)
    return fused.next_maneuver

  def _providers(self):
    router = corner_router()
    fleet = TeslaFleetNavProvider(router=router, fixture={"active": True, "dest_lat": DEST[0], "dest_lon": DEST[1]})
    return {"osm": OsmProvider(cameras=[], router=router), "fleet destination": fleet}

  def test_distance_counts_down_to_the_turn(self):
    for name, provider in self._providers().items():
      for north_m in (0.0, 400.0, 900.0, 1500.0, 2100.0, 2250.0):
        with self.subTest(source=name, north_m=north_m):
          turn = self._next(provider, north_m)
          self.assertEqual((turn.maneuver_type, turn.modifier), ("turn", "right"))
          self.assertAlmostEqual(turn.distance_m, CORNER_M - north_m, delta=TOL_M)

  def test_car_before_the_first_node(self):
    for name, provider in self._providers().items():
      with self.subTest(source=name):
        self.assertAlmostEqual(self._next(provider, -150.0).distance_m, CORNER_M + 150.0, delta=TOL_M)

  def test_turn_behind_the_car_is_dropped(self):
    for name, provider in self._providers().items():
      with self.subTest(source=name):
        ahead = self._next(provider, CORNER_M, 500.0)
        self.assertEqual(ahead.maneuver_type, "arrive")
        self.assertAlmostEqual(ahead.distance_m, AFTER_CORNER_M - 500.0, delta=TOL_M)

  def test_leaving_the_route_plans_again(self):
    provider = OsmProvider(cameras=[], router=corner_router())
    provider.fetch(*at(1500.0), DEST, NOW)
    kept = provider.follower.route(*at(2200.0), *DEST)
    self.assertEqual(kept.steps[0].node_id, "mid")
    self.assertIsNot(provider.follower.route(*at(1500.0, 2000.0), *DEST), kept)
    self.assertIsNot(provider.follower.route(*at(1500.0), *at(CORNER_M, 15000.0)), kept)


class TestRouteLineManeuverDistance(unittest.TestCase):
  def _fleet_next(self, router, line, north_m: float, east_m: float = 0.0):
    encoded = base64.b64encode(encode_polyline(line).encode("ascii")).decode("ascii")
    state = parse_telemetry_payload({"RouteLine": encoded, "DestinationName": "Synthetic"})
    provider = TeslaFleetNavProvider(router=router, fixture={"active": True, "geometry": state.geometry})
    snap = provider.fetch(*at(north_m, east_m), None, NOW)
    self.assertEqual(snap.raw["route_source"], "RouteLine")
    return snap.maneuvers

  def test_corner_without_a_graph(self):
    router = UAEOfflineRouter({"nodes": [], "edges": []})
    for side, sign in (("left", -1.0), ("right", 1.0)):
      line = [at(0.0), at(800.0), at(1500.0), at(1500.0, sign * 70.0), at(1500.0, sign * 900.0)]
      for north_m in (0.0, 500.0, 1100.0, 1450.0):
        with self.subTest(side=side, north_m=north_m):
          turn = self._fleet_next(router, line, north_m)[0]
          self.assertEqual((turn.maneuver_type, turn.modifier), ("turn", side))
          self.assertAlmostEqual(turn.distance_m, 1500.0 - north_m, delta=TOL_M)

  def test_every_corner_is_measured_from_the_car(self):
    router = UAEOfflineRouter({"nodes": [], "edges": []})
    line = [at(0.0), at(1000.0), at(1000.0, 600.0), at(1900.0, 600.0)]
    turns = self._fleet_next(router, line, 200.0)
    self.assertEqual([t.modifier for t in turns], ["right", "left"])
    self.assertAlmostEqual(turns[0].distance_m, 800.0, delta=TOL_M)
    self.assertAlmostEqual(turns[1].distance_m, 1400.0, delta=TOL_M)
    after_first = self._fleet_next(router, line, 1000.0, 100.0)
    self.assertEqual([t.modifier for t in after_first], ["left"])
    self.assertAlmostEqual(after_first[0].distance_m, 500.0, delta=TOL_M)

  def test_exit_matched_to_the_graph(self):
    # Two-way roads that go on past both ends, so every node on the line can be matched
    spots = {"before": at(-9000.0), "start": at(0.0), "corner": at(CORNER_M), "end": at(CORNER_M, AFTER_CORNER_M),
             "after": at(CORNER_M, 2 * AFTER_CORNER_M)}
    names = list(spots)
    router = UAEOfflineRouter({
      "nodes": [{"id": k, "lat": lat, "lon": lon} for k, (lat, lon) in spots.items()],
      "edges": [{"from": a, "to": b, "bearing": 90.0 if a in ("corner", "end") else 0.1,
                 "maneuver_type": "off ramp" if a == "corner" else "continue",
                 "maneuver_modifier": "right" if a == "corner" else "straight"} for a, b in itertools.pairwise(names)],
    })
    line = [at(0.0), at(TO_MID_M), at(CORNER_M), at(CORNER_M, AFTER_CORNER_M)]
    for north_m in (0.0, 900.0, 2200.0):
      with self.subTest(north_m=north_m):
        turn = self._fleet_next(router, line, north_m)[0]
        self.assertEqual((turn.maneuver_type, turn.modifier), ("off ramp", "right"))
        self.assertAlmostEqual(turn.distance_m, CORNER_M - north_m, delta=TOL_M)

  def test_straight_route_line_still_has_a_maneuver(self):
    router = UAEOfflineRouter({"nodes": [], "edges": []})
    ahead = self._fleet_next(router, [at(0.0), at(800.0), at(1500.0)], 300.0)
    self.assertEqual([(m.maneuver_type, m.modifier) for m in ahead], [("continue", "straight")])
    self.assertAlmostEqual(ahead[0].distance_m, 1200.0, delta=TOL_M)

  def test_next_maneuver_along(self):
    line = [at(0.0), at(1000.0), at(1000.0, 600.0)]
    turn = next_maneuver_along(line, *at(700.0))
    assert turn is not None
    self.assertAlmostEqual(turn.distance_m, 300.0, delta=TOL_M)


class _SubMaster(dict):
  """Just carState and a GPS fix, which is all the fusion path reads."""

  def __init__(self, north_m: float, east_m: float = 0.0):
    lat, lon = at(north_m, east_m)
    super().__init__(
      carState=SimpleNamespace(vEgo=30.0, standstill=False, gasPressed=False, brakePressed=False, leftBlinker=False,
                               rightBlinker=False, leftBlindspot=False, rightBlindspot=False),
      gpsLocation=SimpleNamespace(latitude=lat, longitude=lon),
    )
    self.alive = {"gpsLocation": True, "navInstruction": False}


class TestDistanceBetweenFusionUpdates(unittest.TestCase):
  """Fusion refreshes every 5 s. At 120 km/h that is 167 m, so the distance has to follow the car in between."""

  def setUp(self):
    router = corner_router()
    self.runtime = FSDRuntime()
    self.runtime.map_fusion_enabled = True
    self.runtime._fusion = MapFusionEngine([OsmProvider(cameras=[], router=router)])
    self.runtime._refresh_fusion(*at(2000.0), DEST)
    self.runtime._fusion_t = time.monotonic()

  def test_distance_follows_the_car(self):
    for north_m in (2000.0, 2120.0, 2250.0):
      with self.subTest(north_m=north_m):
        inp = self.runtime.build_inputs(_SubMaster(north_m))
        self.assertEqual(inp.nav_desire, "turnRight")
        self.assertAlmostEqual(inp.nav_maneuver_m, CORNER_M - north_m, delta=TOL_M)

  def test_passed_turn_is_not_repeated(self):
    inp = self.runtime.build_inputs(_SubMaster(CORNER_M, 60.0))
    self.assertEqual(inp.nav_desire, "none")
    self.assertEqual(inp.map_lane_desire, "none")


if __name__ == "__main__":
  unittest.main()
