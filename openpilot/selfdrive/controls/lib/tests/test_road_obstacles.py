import math
import time
import unittest
from types import SimpleNamespace
from typing import Any

import numpy as np

from openpilot.common.realtime import DT_MDL
from openpilot.selfdrive.controls.lib.heliora_detector.cones import CONE_CLASSES, SURE_SCORE, ConeNet
from openpilot.selfdrive.controls.lib.heliora_detector.detectord import CONE_IDS, cone_tracks, cones_can_look
from openpilot.selfdrive.controls.lib.heliora_detector.geometry import Position
from openpilot.selfdrive.controls.lib.heliora_detector.views import FAR, NEAR, VIEW_H, VIEW_W
from openpilot.selfdrive.controls.lib.heliora_detector.yolox import PLANNER_PROB, Detection
from openpilot.selfdrive.controls.lib.road_obstacles import CAMERA_TO_BUMPER_M, MAX_DECEL, MAYBE_DECEL, ZONE_ACCEL, RoadObstacles

V = 15.0


def drive(road, things, seconds, v_ego=V, look_every=0.5, **path):
  """things: class, distance from the camera at the start, side (+ = left) and speed. Returns the hardest braking asked for."""
  hardest, looks, tracks = 0.0, 0, []
  for frame in range(round(seconds / DT_MDL)):
    t = (frame + 1) * DT_MDL
    if frame % round(look_every / DT_MDL) == 0:
      looks += 1
      tracks = [SimpleNamespace(**{"class": cls}, trackId=100 * looks + i, dRel=s + (v - v_ego) * t, yRel=y, prob=0.7, dRelStd=2.0, yRelStd=0.2)
                for i, (cls, s, y, v) in enumerate(things)]
    road.update(SimpleNamespace(available=True, frameAgeMs=0.0, tracks=tracks), v_ego, **path)
    hardest = min(hardest, road.accel(v_ego))
  return hardest


class TestRoadObstacles(unittest.TestCase):
  def setUp(self):
    self.road = RoadObstacles()

  def test_brakes_for_what_lies_in_our_way(self):
    for cls in ("cone", "debris"):
      with self.subTest(cls):
        road = RoadObstacles()
        self.assertAlmostEqual(drive(road, [(cls, 50.0, 0.0, 0.0)], 2.0), -MAX_DECEL)
        self.assertEqual([o.cls for o in road.in_way], [cls])
        self.assertAlmostEqual(road.ahead(road.in_way[0]), 20.0 - CAMERA_TO_BUMPER_M, delta=1.0)

  def test_a_single_look_is_not_enough_to_brake_hard(self):
    self.assertEqual(drive(self.road, [("debris", 20.0, 0.0, 0.0)], 0.45), 0.0)
    self.road.reset()
    self.assertAlmostEqual(drive(self.road, [("cone", 20.0, 0.0, 0.0)], 0.45), -MAYBE_DECEL, delta=0.15)
    self.assertEqual(self.road.sure, [])

  def test_a_look_that_is_published_again_counts_once(self):
    drive(self.road, [("cone", 60.0, 0.0, 0.0)], 1.9, look_every=2.0)
    self.assertEqual([o.looks for o in self.road.found], [1])

  def test_cones_in_a_row_confirm_each_other(self):
    drive(self.road, [("cone", 40.0, 0.0, 0.0), ("cone", 50.0, 0.0, 0.0)], 0.1)
    self.assertEqual(len(self.road.in_way), 2)

  def test_ignores_what_moves_with_the_traffic(self):
    self.assertEqual(drive(self.road, [("debris", 20.0, 0.0, V)], 5.0), 0.0)
    self.assertEqual(self.road.sure, [])

  def test_ignores_what_is_not_in_our_way(self):
    self.assertEqual(drive(self.road, [("debris", 50.0, 3.2, 0.0)], 3.0), 0.0)
    self.assertEqual(self.road.speed_cap(30.0), math.inf)

  def test_measures_the_side_from_the_path(self):
    """In a bend, what is straight ahead of us is not in our way."""
    drive(self.road, [("debris", 50.0, 0.0, 0.0)], 1.0, path_x=[0.0, 40.0, 80.0], path_y=[3.0, 3.0, 3.0])
    self.assertEqual(self.road.in_way, [])
    self.assertEqual(len(self.road.sure), 1)

  def test_slow_through_roadworks_and_normal_speed_after_them(self):
    row = [("cone", 30.0 + 8.0 * i, -3.0, 0.0) for i in range(4)]
    drive(self.road, row, 1.0)
    self.assertAlmostEqual(self.road.speed_cap(100 / 3.6) * 3.6, 70.0)
    self.assertAlmostEqual(self.road.speed_cap(140 / 3.6) * 3.6, 80.0)
    self.assertEqual(self.road.accel(V), ZONE_ACCEL)
    drive(self.road, [], 15.0)
    self.assertEqual(self.road.speed_cap(100 / 3.6), math.inf)
    self.assertEqual(self.road.accel(V), math.inf)

  def test_a_lane_with_something_in_it_is_not_free(self):
    drive(self.road, [("cone", 30.0, 3.5, 0.0)], 1.0)
    self.assertFalse(self.road.side_free(1.0))
    self.assertTrue(self.road.side_free(-1.0))

  def test_passes_only_when_one_side_is_free(self):
    drive(self.road, [("cone", 50.0, -1.8, 0.0)], 1.0)
    (distance, side, half_width), = self.road.to_pass()
    self.assertAlmostEqual(distance, 35.0 - CAMERA_TO_BUMPER_M, delta=1.0)
    self.assertAlmostEqual(side, -1.8, delta=0.01)
    self.assertEqual(half_width, 0.2)
    self.road.reset()
    drive(self.road, [("cone", 50.0, -1.8, 0.0), ("cone", 52.0, 1.8, 0.0)], 1.0)
    self.assertEqual(self.road.to_pass(), [])

  def test_waits_for_what_lies_right_in_front(self):
    drive(self.road, [("cone", 8.0, 0.0, 0.0)], 2.0, v_ego=0.0)
    self.assertLess(self.road.accel(0.0), 0.0)

  def test_nothing_without_the_detector(self):
    for tracks in (None, SimpleNamespace(available=False, tracks=[], frameAgeMs=0.0)):
      self.road.update(tracks, V)
      self.assertEqual((self.road.accel(V), self.road.speed_cap(30.0), self.road.to_pass(), self.road.sure), (math.inf, math.inf, [], []))


class TestCones(unittest.TestCase):
  def test_reads_the_boxes_of_the_model(self):
    net = ConeNet()
    boxes, scores = np.zeros((1, 50, 4), np.float32), np.zeros((1, 50, 365), np.float32)
    boxes[0, :4] = [[100, 100, 110, 120], [101, 100, 111, 120], [300, 100, 320, 130], [400, 90, 420, 130]]
    scores[0, 0, CONE_CLASSES[1]], scores[0, 1, CONE_CLASSES[1]] = 0.5, 0.3  # the same cone twice
    scores[0, 2, CONE_CLASSES[0]] = 0.15
    scores[0, 3, 5] = 0.9  # something else
    seen = []
    net.session = SimpleNamespace(run=lambda _names, inputs: seen.append(inputs) or [boxes, scores])
    net.available, net.input_name = True, "images"
    image = np.zeros((VIEW_H, VIEW_W, 3), np.uint8)
    image[..., 2] = 255  # red, in BGR
    far, near = net.find(image, FAR), net.find(image, NEAR)
    self.assertEqual(seen[0]["images"].shape, (1, 3, VIEW_H, VIEW_W))
    self.assertEqual(seen[0]["images"][0, :, 0, 0].tolist(), [1.0, 0.0, 0.0])
    self.assertEqual([d.box[0] for d in far], [100.0, 300.0])
    self.assertTrue(all(d.cls == "cone" and d.prob > PLANNER_PROB for d in far))
    self.assertLess(SURE_SCORE[FAR.name], 0.15)
    self.assertLess(near[1].prob, PLANNER_PROB)  # a faint box counts only far away

  def test_the_shipped_model_sees_nothing_in_an_empty_picture(self):
    net = ConeNet()
    if not net.available:
      self.skipTest(net.fallback_reason)
    self.assertEqual(net.find(np.full((VIEW_H, VIEW_W, 3), 114, np.uint8), FAR), [])

  def test_looks_twice_as_often_near_cones(self):
    net = ConeNet()
    net.session, net.available = SimpleNamespace(due=lambda: True), True
    now = time.monotonic()
    net.looked_t = now - 0.6
    self.assertFalse(net.due())
    net.seen_t = now - 2.0
    self.assertTrue(net.due())
    net.seen_t, net.looked_t = now - 20.0, now - 1.0
    self.assertTrue(net.due())

  def test_people_go_first(self):
    cones: Any = SimpleNamespace(due=lambda: True)
    not_due: Any = SimpleNamespace(due=lambda: False)
    def track(cls, d, y):
      return SimpleNamespace(cls=cls, d_rel=d, y_rel=y)
    self.assertTrue(cones_can_look(cones, []))
    self.assertTrue(cones_can_look(cones, [track("vehicle", 20.0, 0.0), track("pedestrian", 60.0, 0.0), track("pedestrian", 20.0, 9.0)]))
    for cls in ("pedestrian", "cyclist", "animal"):
      self.assertFalse(cones_can_look(cones, [track(cls, 20.0, 3.0)]))
    self.assertFalse(cones_can_look(not_due, []))

  def test_every_box_is_a_track_of_its_own(self):
    found = [(Detection("cone", 0.8, (0.0, 0.0, 10.0, 20.0)), Position(20.0 + i, 1.0, 2.0, 0.3)) for i in range(2)]
    tracks = cone_tracks(found, FAR.name, CONE_IDS)
    self.assertEqual([t.track_id for t in tracks], [CONE_IDS, CONE_IDS + 1])
    self.assertEqual([(t.cls, t.d_rel, t.y_rel, t.d_rel_std) for t in tracks], [("cone", 20.0, 1.0, 2.0), ("cone", 21.0, 1.0, 2.0)])


if __name__ == "__main__":
  unittest.main()
