"""Tests for the Heliora detector geometry, overlay fusion, and fallback."""
from __future__ import annotations

import unittest

import numpy as np

from openpilot.selfdrive.controls.lib.heliora_detector.geometry import box_to_range_bearing
from openpilot.selfdrive.controls.lib.heliora_detector.yolox import YoloxNano, letterbox
from openpilot.selfdrive.controls.lib.heliora_longitudinal_safety import (
  HelioraLongitudinalSafety,
  leads_from_object_tracks,
)


class TestHelioraDetector(unittest.TestCase):
  def test_ground_plane_range_increases_as_box_rises_in_image(self):
    near = box_to_range_bearing((900, 700, 1020, 980), 1928, 1208, 40.0, 1.22, 0.0)
    far = box_to_range_bearing((940, 520, 990, 610), 1928, 1208, 40.0, 1.22, 0.0)
    self.assertGreater(far[0], near[0])
    self.assertGreater(near[0], 1.5)

  def test_overlay_falls_back_when_detector_absent(self):
    safety = HelioraLongitudinalSafety()
    safety.set_enabled(True)
    tracks = {"available": False, "tracks": [{
      "class": "pedestrian", "dRel": 18.0, "yRel": 0.2, "vLead": 0.0, "prob": 0.9,
    }]}
    self.assertEqual(leads_from_object_tracks(tracks), [])
    radar = type("R", (), {"leadOne": type("L", (), {"present": False})(),
                           "leadTwo": type("L", (), {"present": False})()})()
    decision = safety.apply_radar(16.0, 0.4, radar, object_tracks=tracks)
    self.assertEqual(decision.a_target, 0.4)
    self.assertFalse(decision.emergency)

  def test_overlay_uses_detector_pedestrian_when_available(self):
    tracks = {"available": True, "tracks": [{
      "class": "pedestrian", "dRel": 18.0, "yRel": 0.3, "vLead": 0.0, "prob": 0.88,
    }]}
    leads = leads_from_object_tracks(tracks)
    self.assertEqual(len(leads), 1)
    self.assertEqual(leads[0].kind, "pedestrian")
    safety = HelioraLongitudinalSafety()
    safety.set_enabled(True)
    radar = type("R", (), {"leadOne": type("L", (), {"present": False})(),
                           "leadTwo": type("L", (), {"present": False})()})()
    decision = safety.apply_radar(16.0, 0.4, radar, object_tracks=tracks)
    self.assertTrue(decision.emergency)
    self.assertLess(decision.a_target, 0.4)
    for _ in range(24):
      decision = safety.apply_radar(16.0, 0.4, radar, object_tracks=tracks)
    self.assertEqual(decision.a_target, -3.48)

  def test_animals_are_kept_as_one_class(self):
    """The model has no camel. It takes one for a horse, a sheep or a cow, and not always for the same."""
    model = YoloxNano("/no/model")
    raw = np.zeros((3, 85), dtype=np.float32)
    raw[:, :5] = [[100, 200, 40, 40, 1.0], [250, 200, 40, 40, 1.0], [350, 200, 40, 40, 1.0]]
    for row, coco_class in enumerate((17, 19, 13)):  # horse, cow, bench
      raw[row, 5 + coco_class] = 0.9
    self.assertEqual([d.cls for d in model.decode(raw, 1.0, 0, 0, 416, 416)], ["animal", "animal"])

  def test_yolox_letterbox_and_blank_infer(self):
    img = np.zeros((240, 320, 3), dtype=np.uint8)
    canvas, _scale, _pad = letterbox(img, 416)
    self.assertEqual(canvas.shape, (416, 416, 3))
    model = YoloxNano()
    # Weights are downloaded on demand. Infer must not throw if they are absent.
    dets = model.infer(img)
    self.assertIsInstance(dets, list)
