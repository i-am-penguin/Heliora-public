"""Tests for the Heliora detector geometry, overlay fusion, and fallback."""
from __future__ import annotations

import unittest
from types import SimpleNamespace

import numpy as np

from openpilot.common.transformations.camera import DEVICE_CAMERAS, get_view_frame_from_calib_frame
from openpilot.selfdrive.controls.lib.heliora_detector.detectord import mounted_camera
from openpilot.selfdrive.controls.lib.heliora_detector.geometry import RoadCamera
from openpilot.selfdrive.controls.lib.heliora_detector.tracker import ObjectTracker
from openpilot.selfdrive.controls.lib.heliora_detector.views import FAR, NEAR, VIEW_H, VIEW_W, WIDE, cut_off, cut_view, view_for_turn
from openpilot.selfdrive.controls.lib.heliora_detector.yolox import Detection, ObjectNet, YoloxNano, _rides_in, letterbox
from openpilot.selfdrive.controls.lib.heliora_longitudinal_safety import (
  HelioraLongitudinalSafety,
  leads_from_object_tracks,
)


class TestHelioraDetector(unittest.TestCase):
  def test_places_from_every_camera_and_mounting(self):
    """The comma four's lens is 1.6 times as wide as the one the distances used to be worked out for, and the camera never sits quite straight."""
    for sensor in ("os04c10", "ox03c10"):
      for rpy in ((0.0, 0.0, 0.0), (0.0, 0.05, -0.03), (0.0, -0.03, 0.04)):
        for wide in (False, True):
          config = DEVICE_CAMERAS[("mici", sensor)].wide_road if wide else DEVICE_CAMERAS[("mici", sensor)].narrow_road
          camera = RoadCamera(config, rpy, 1.3)
          for ahead, right in ((12.0, 1.5), (30.0, -4.0), (55.0, 3.0)):
            with self.subTest(sensor=sensor, rpy=rpy, wide=wide, ahead=ahead):
              # corners of a sign as wide as it is flat, standing on the road
              world = np.array([[ahead, right + dx, down] for dx in (-0.3, 0.3) for down in (1.3, 0.3)])
              seen = (config.intrinsics @ get_view_frame_from_calib_frame(*rpy, 0.0)[:, :3] @ world.T).T
              px = seen[:, :2] / seen[:, 2:]
              pos = camera.locate(Detection("debris", 0.9, (*px.min(axis=0), *px.max(axis=0)), 81))
              self.assertAlmostEqual(pos.ahead / ahead, 1.0, delta=0.01)
              self.assertAlmostEqual(pos.left, -right, delta=0.1)

  def test_a_nodding_car_does_not_move_people_much(self):
    """5 mrad is a usual amount. From the road alone, somebody 50 m away would be 42 or 63 m away."""
    camera = RoadCamera(DEVICE_CAMERAS[("mici", "os04c10")].narrow_road, (0.0, 0.0, 0.0), 1.25)
    f, d = camera.config.focal_length, 50.0
    for nod in (-0.005, 0.005):
      feet = 380 + f * (1.25 / d + nod)
      person = Detection("pedestrian", 0.9, (660.0, feet - f * 1.75 / d, 680.0, feet), 0)
      self.assertAlmostEqual(camera.locate(person).ahead, d, delta=5.0)
    beyond = camera.locate(Detection("debris", 0.9, (660.0, 300.0, 680.0, 370.0), 81))
    self.assertEqual(beyond.ahead, 140.0)
    self.assertGreater(beyond.ahead_std, 50.0)

  def test_views_read_the_rows_as_camerad_writes_them(self):
    """Every row of a camera buffer has padding at its end. Without skipping it, the whole picture is sheared."""
    width, height, stride = 1344, 760, 1408
    y = np.full((height, stride), 50, np.uint8)
    y[100:700, 700:710] = 200  # an upright post
    y[:, width:] = 255  # padding, which must never be seen
    uv = np.full((height // 2, stride), 128, np.uint8)
    buf = SimpleNamespace(data=np.concatenate([y.ravel(), uv.ravel()]).tobytes(), width=width, height=height, stride=stride, uv_offset=y.size)
    for view, focal in ((FAR, 1141.5), (NEAR, 1141.5), (WIDE, 425.25)):
      with self.subTest(view.name):
        cut = cut_view(buf, view, (672.0, 380.0), focal)
        self.assertEqual(cut.image.shape, (VIEW_H, VIEW_W, 3))
        self.assertLess(cut.image.max(), 201)
        rows, cols = np.nonzero(cut.image[..., 1] > 150)
        x1, _, x2, _ = cut.to_frame((cols.min(), rows.min(), cols.max(), rows.max()))
        self.assertAlmostEqual(x1, 700, delta=cut.step)
        self.assertAlmostEqual(x2, 709, delta=cut.step)
        self.assertGreater(len(set(rows)), 200)
    np.testing.assert_array_equal(cut_view(buf, NEAR, (100.0, 380.0), 1141.5).image[:, 0], np.full((VIEW_H, 3), 114))  # left of the frame

  def test_every_view_gets_its_turn(self):
    self.assertEqual([view_for_turn(i, 20.0).name for i in range(5)], ["far", "near", "far", "wide", "far"])
    self.assertEqual([view_for_turn(i, 3.0).name for i in range(5)], ["far", "wide", "near", "wide", "far"])

  def test_the_far_view_leaves_what_it_cuts_off_to_the_others(self):
    close, whole = (240.0, 20.0, 400.0, 255.0), (300.0, 80.0, 320.0, 120.0)
    self.assertEqual([cut_off(v, b) for v in (FAR, NEAR) for b in (close, whole)], [True, False, False, False])

  def test_waits_for_the_calibration(self):
    sm = SimpleNamespace(seen={"extrinsicsCalibration": True, "deviceState": True, "narrowRoadCameraState": False})
    self.assertIsNone(mounted_camera(sm, False))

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

  def test_a_van_is_one_vehicle(self):
    raw = np.zeros((2, 85), dtype=np.float32)
    raw[:, :5] = [[100, 200, 40, 40, 1.0], [101, 200, 40, 41, 1.0]]
    raw[0, 5 + 2], raw[1, 5 + 7] = 0.9, 0.8  # car, truck
    found = YoloxNano("/no/model").decode(raw, 1.0, 0, 0, 416, 416)
    self.assertEqual([(d.cls, d.coco_class) for d in found], [("vehicle", 2)])

  def test_classes_of_one_kind_count_together(self):
    raw = np.zeros((3, 85), dtype=np.float32)
    raw[:, :5] = [[100, 200, 40, 40, 1.0], [250, 200, 40, 40, 1.0], [350, 200, 40, 40, 1.0]]
    raw[0, [5 + 17, 5 + 18, 5 + 19]] = 0.3  # a horse, a sheep or a cow
    raw[1, [5 + 17, 5 + 13]] = 0.4, 0.8  # rather a bench
    raw[2, 5 + 39] = 0.3  # hardly a bottle
    found = YoloxNano("/no/model", 0.55).decode(raw, 1.0, 0, 0, 416, 416)
    self.assertEqual([d.cls for d in found], ["animal"])
    self.assertAlmostEqual(found[0].prob, 1 - 0.7 ** 3, places=5)

  def test_yolox_letterbox_and_blank_infer(self):
    img = np.zeros((240, 320, 3), dtype=np.uint8)
    canvas, _scale, _pad = letterbox(img, 416)
    self.assertEqual(canvas.shape, (416, 416, 3))
    self.assertEqual(YoloxNano("/no/model").infer(img), [])

  def test_road_users_and_debris_come_from_one_look(self):
    """The model says 80 classes for every cell of a 640x256 picture."""
    cells = sum((VIEW_H // s) * (VIEW_W // s) for s in (8, 16, 32))
    raw = np.zeros((1, cells, 85), np.float32)

    def put(row, col, coco_class, score):  # in the finest grid
      raw[0, 640 // 8 * row + col, 2:4] = 1.0  # 22 px
      raw[0, 640 // 8 * row + col, [4, 5 + coco_class]] = 1.0, score
    put(5, 40, 0, 0.9)  # a person
    put(5, 41, 26, 0.9)  # with a handbag
    put(20, 10, 24, 0.9)  # a backpack on the road
    put(5, 70, 9, 0.9)  # a traffic light

    net = ObjectNet("/no/model")
    net.session, net.available = SimpleNamespace(run=lambda _names, _inputs: [raw]), True
    found = net.infer(np.zeros((VIEW_H, VIEW_W, 3), np.uint8))
    self.assertEqual([(d.cls, d.coco_class) for d in found], [("pedestrian", 0), ("debris", 24)])
    self.assertGreater(found[1].prob, 0.55)

  def test_letters_on_the_road_are_no_cars(self):
    camera = RoadCamera(DEVICE_CAMERAS[("mici", "os04c10")].narrow_road, (0.0, 0.01, -0.02), 1.25)
    x, horizon = camera.horizon
    for ahead in (12.0, 25.0, 50.0):
      below = camera.config.focal_length * 1.25 / ahead  # where the road is
      for height, paint in ((0.3, True), (1.4, False)):
        box = (x - 20.0, horizon + below * (1.0 - height / 1.25), x + 20.0, horizon + below)
        self.assertEqual(camera.painted(Detection("vehicle", 0.9, box, 2)), paint)
        self.assertFalse(camera.painted(Detection("debris", 0.9, box, 26)))

  def test_passengers_are_not_on_the_road(self):
    car = Detection("vehicle", 0.9, (200.0, 100.0, 300.0, 180.0), 2)
    self.assertTrue(_rides_in(Detection("pedestrian", 0.6, (230.0, 105.0, 250.0, 135.0), 0), car))
    self.assertFalse(_rides_in(Detection("pedestrian", 0.6, (230.0, 105.0, 255.0, 185.0), 0), car))  # in front of it
    self.assertFalse(_rides_in(Detection("pedestrian", 0.6, (290.0, 100.0, 330.0, 150.0), 0), car))  # beside it

  def test_an_unsure_look_continues_a_sure_track(self):
    """But it starts none, and it is not enough for a vehicle."""
    at = RoadCamera(DEVICE_CAMERAS[("mici", "os04c10")].narrow_road, (0.0, 0.0, 0.0), 1.25).locate
    for cls, probs, last in (("pedestrian", (0.7, 0.2, 0.2), 0.55), ("pedestrian", (0.2, 0.2), 0.2), ("vehicle", (0.7, 0.2), 0.2)):
      tracker = ObjectTracker()
      for prob in probs:
        det = Detection(cls, prob, (300.0, 400.0, 320.0, 440.0), 0)
        out = tracker.update([(det, at(det))], 0.1, 10.0)
      self.assertAlmostEqual(out[0].prob, last)

  def test_the_model_takes_the_views(self):
    try:
      import onnxruntime  # noqa: F401
    except Exception as exc:
      self.skipTest(f"onnxruntime unavailable: {exc}")
    net = ObjectNet()
    self.assertTrue(net.available, net.fallback_reason)
    self.assertEqual(net.session.get_inputs()[0].shape, [1, 3, VIEW_H, VIEW_W])
    self.assertEqual(net.infer(np.full((VIEW_H, VIEW_W, 3), 114, np.uint8)), [])


if __name__ == "__main__":
  unittest.main()
