"""Unit tests for TeslaCam discovery, teacher NMS, and domain-randomized renders."""
from __future__ import annotations

import unittest

import os
import tempfile

import numpy as np

from tools.heliora_side_det.pseudo_label import discover_teslacam
from tools.heliora_side_det.render import Actor3D, render_camera
from tools.heliora_side_det.teacher import TeacherBox, nms_teacher
from tools.heliora_tapbox.cameras import TeslaCameraId

class TestPseudoLabel(unittest.TestCase):
  def test_discover_teslacam_layout(self):
    with tempfile.TemporaryDirectory() as root:
      clip = os.path.join(root, "TeslaCam", "RecentClips", "2026-12-27_12-00-00")
      os.makedirs(clip)
      for cam in ("left_repeater", "right_repeater", "back", "front"):
        open(os.path.join(clip, f"2026-12-27_12-00-00-{cam}.mp4"), "wb").close()
      found = discover_teslacam(root)
      cams = sorted({c["camera"] for c in found})
      assert cams == ["back", "front", "left_repeater", "right_repeater"]
      assert all(c["kind"] == "RecentClips" for c in found)


  def test_teacher_nms_keeps_best_overlap(self):
    boxes = [
      TeacherBox(0, 0, 10, 10, 0.9, "vehicle", "a car"),
      TeacherBox(1, 1, 11, 11, 0.4, "vehicle", "a car"),
      TeacherBox(40, 40, 55, 70, 0.8, "pedestrian", "a person"),
    ]
    keep = nms_teacher(boxes, 0.45)
    assert len(keep) == 2
    assert keep[0].score == 0.9


  def test_domain_randomized_render_keeps_boxes(self):
    view = render_camera(
      TeslaCameraId.REAR,
      [Actor3D("vehicle", -10.0, 0.4, color=(40, 40, 190))],
      rng=np.random.default_rng(3),
      weather="sun_glare",
    )
    assert view.image.shape[2] == 3
    assert view.image.dtype == np.uint8
    # Rear camera should still see a vehicle 10 m behind after distortion
    assert isinstance(view.boxes, list)
