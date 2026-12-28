"""Fusion rules for Tesla CAN lights and the sunnypilot road-camera classifier."""
from __future__ import annotations

import unittest

from openpilot.selfdrive.heliora.fsd_parity import TL_GREEN, TL_NONE, TL_RED, TL_YELLOW
from openpilot.selfdrive.heliora.light_vision import (
  CHRONOS_DROP_IN,
  fuse_traffic_sources,
  label_to_lights,
)


class TestLightFusion(unittest.TestCase):
  def test_can_primary_when_vision_silent(self):
    light, stop, _ = fuse_traffic_sources(TL_RED, TL_NONE, False, False)
    self.assertEqual(light, TL_RED)
    self.assertFalse(stop)

  def test_vision_covers_can_miss(self):
    light, stop, give = fuse_traffic_sources(TL_NONE, TL_RED, False, True, False, False)
    self.assertEqual(light, TL_RED)
    self.assertTrue(stop)

  def test_conflict_takes_cautious_red(self):
    light, _, _ = fuse_traffic_sources(TL_GREEN, TL_RED, False, False)
    self.assertEqual(light, TL_RED)
    light, _, _ = fuse_traffic_sources(TL_RED, TL_GREEN, False, False)
    self.assertEqual(light, TL_RED)
    light, _, _ = fuse_traffic_sources(TL_GREEN, TL_YELLOW, False, False)
    self.assertEqual(light, TL_YELLOW)

  def test_classifier_labels(self):
    self.assertEqual(label_to_lights("other_sign:traffic_light_red", 0.9).traffic_light, TL_RED)
    self.assertEqual(label_to_lights("other_sign:traffic_light_amber", 0.9).traffic_light, TL_YELLOW)
    self.assertEqual(label_to_lights("other_sign:traffic_light_green", 0.9).traffic_light, TL_GREEN)
    self.assertTrue(label_to_lights("other_sign:stop", 0.9).stop_sign)
    self.assertTrue(label_to_lights("other_sign:give_way", 0.9).give_way)
    self.assertEqual(label_to_lights("other_sign:traffic_light_red", 0.2).traffic_light, TL_NONE)

  def test_chronos_not_drop_in(self):
    self.assertFalse(CHRONOS_DROP_IN)


if __name__ == "__main__":
  unittest.main()
