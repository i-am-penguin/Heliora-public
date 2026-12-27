"""Tests for the Heliora detector geometry, overlay fusion, and fallback."""
from __future__ import annotations

import numpy as np

from openpilot.selfdrive.controls.lib.heliora_detector.geometry import box_to_range_bearing
from openpilot.selfdrive.controls.lib.heliora_detector.yolox import YoloxNano, letterbox
from openpilot.selfdrive.controls.lib.heliora_longitudinal_safety import (
  HelioraLongitudinalSafety,
  leads_from_object_tracks,
)


def test_ground_plane_range_increases_as_box_rises_in_image():
  near = box_to_range_bearing((900, 700, 1020, 980), 1928, 1208, 40.0, 1.22, 0.0)
  far = box_to_range_bearing((940, 520, 990, 610), 1928, 1208, 40.0, 1.22, 0.0)
  assert far[0] > near[0] > 1.5


def test_overlay_falls_back_when_detector_absent():
  safety = HelioraLongitudinalSafety()
  safety.set_enabled(True)
  tracks = {"available": False, "tracks": [{
    "class": "pedestrian", "dRel": 18.0, "yRel": 0.2, "vLead": 0.0, "prob": 0.9,
  }]}
  assert leads_from_object_tracks(tracks) == []
  radar = type("R", (), {"leadOne": type("L", (), {"present": False})(),
                         "leadTwo": type("L", (), {"present": False})()})()
  decision = safety.apply_radar(16.0, 0.4, radar, object_tracks=tracks)
  assert decision.a_target == 0.4
  assert decision.emergency is False


def test_overlay_uses_detector_pedestrian_when_available():
  tracks = {"available": True, "tracks": [{
    "class": "pedestrian", "dRel": 18.0, "yRel": 0.3, "vLead": 0.0, "prob": 0.88,
  }]}
  leads = leads_from_object_tracks(tracks)
  assert len(leads) == 1 and leads[0].kind == "pedestrian"
  safety = HelioraLongitudinalSafety()
  safety.set_enabled(True)
  radar = type("R", (), {"leadOne": type("L", (), {"present": False})(),
                         "leadTwo": type("L", (), {"present": False})()})()
  decision = safety.apply_radar(16.0, 0.4, radar, object_tracks=tracks)
  assert decision.emergency is True
  assert decision.a_target == -3.48


def test_yolox_letterbox_and_blank_infer():
  img = np.zeros((240, 320, 3), dtype=np.uint8)
  canvas, _scale, _pad = letterbox(img, 416)
  assert canvas.shape == (416, 416, 3)
  model = YoloxNano()
  # Model may be present via LFS; either way infer must not throw.
  dets = model.infer(img)
  assert isinstance(dets, list)
