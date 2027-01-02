import gzip
import struct
import unittest
from pathlib import Path

from openpilot.selfdrive.heliora.bump_gate_v7 import (
  CAMERA_SURE_FRAMES, CAMERA_SURE_PROB, MAP_CAMERA_PROB, MAX_BUMP_SPEED, BumpGateV7,
)
from openpilot.selfdrive.heliora.speed_bump_vision import SeenBump

DATA = Path(__file__).resolve().parents[1] / "data"


def first_highway():
  raw = gzip.open(DATA / "uae_highway_class.bin.gz", "rb").read()
  lat_i, lon_i, _cls = struct.unpack_from("<iiB", raw, 9)
  return lat_i / 1e7, lon_i / 1e7


def bump(prob):
  return SeenBump(25.0, -2.0, 2.0, prob)


class TestBumpGateV7(unittest.TestCase):
  @classmethod
  def setUpClass(cls):
    cls.gate = BumpGateV7()
    cls.hw = first_highway()

  def test_off_above_40_kmh(self):
    g = BumpGateV7()
    for kph in (40.1, 50.0, 80.0, 120.0):
      v = kph / 3.6
      self.assertFalse(g.allowed(v, 25.2, 55.3))
      out = g.filter_bumps([bump(0.99)], v, 25.2, 55.3, 90.0)
      self.assertEqual(out, [])

  def test_on_at_or_below_40_when_not_highway(self):
    g = BumpGateV7()
    # open desert coordinate, not on a highway sample
    self.assertTrue(g.allowed(MAX_BUMP_SPEED, 23.0, 53.0))
    self.assertTrue(g.allowed(20.0 / 3.6, 23.0, 53.0))

  def test_off_on_highway_class_even_when_slow(self):
    g = BumpGateV7()
    lat, lon = self.hw
    self.assertTrue(g.road_is_highway(lat, lon))
    self.assertFalse(g.allowed(20.0 / 3.6, lat, lon))
    self.assertEqual(g.filter_bumps([bump(0.99)], 10.0, lat, lon, 0.0), [])
    for road_class in ("motorway", "trunk", "primary", "motorway_link", "trunk_link", "primary_link"):
      self.assertFalse(g.allowed(5.0, 23.0, 53.0, road_class))

  def test_camera_alone_needs_consecutive_sure_frames(self):
    g = BumpGateV7()
    lat, lon, heading = 23.0, 53.0, 0.0
    sure = [bump(CAMERA_SURE_PROB + 0.01)]
    for _ in range(CAMERA_SURE_FRAMES - 1):
      self.assertEqual(g.filter_bumps(sure, 8.0, lat, lon, heading), [])
    self.assertEqual(len(g.filter_bumps(sure, 8.0, lat, lon, heading)), 1)
    # a weak frame resets the streak
    self.assertEqual(g.filter_bumps([bump(0.2)], 8.0, lat, lon, heading), [])
    self.assertEqual(g.sure_frames, 0)

  def test_weak_camera_does_not_pass_without_map(self):
    g = BumpGateV7()
    out = g.filter_bumps([bump(MAP_CAMERA_PROB + 0.01)], 8.0, 23.0, 53.0, 0.0)
    self.assertEqual(out, [])

  def test_mapped_bump_ahead_accepts_camera_agreement(self):
    g = BumpGateV7()
    # find a local mapped bump and stand just south of it, heading north
    raw = gzip.open(DATA / "uae_speed_bumps.bin.gz", "rb").read()
    n = struct.unpack_from("<I", raw, 5)[0]
    chosen = None
    for i in range(n):
      lat_i, lon_i, _kind, klass = struct.unpack_from("<iiBB", raw, 9 + i * 10)
      if klass == 0:
        chosen = (lat_i / 1e7, lon_i / 1e7)
        break
    self.assertIsNotNone(chosen)
    blat, blon = chosen
    lat = blat - 30.0 / 111320.0
    lon = blon
    if g.road_is_highway(lat, lon):
      self.skipTest("sample mapped bump is beside a highway-class road")
    self.assertTrue(g.mapped_ahead(lat, lon, 0.0))
    out = g.filter_bumps([bump(MAP_CAMERA_PROB + 0.01)], 8.0, lat, lon, 0.0)
    self.assertEqual(len(out), 1)
    out = g.filter_bumps([bump(MAP_CAMERA_PROB - 0.05)], 8.0, lat, lon, 0.0)
    self.assertEqual(out, [])


if __name__ == "__main__":
  unittest.main()
