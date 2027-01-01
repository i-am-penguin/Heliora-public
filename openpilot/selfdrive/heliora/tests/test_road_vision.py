import unittest

import numpy as np

from openpilot.selfdrive.heliora.road_vision import DISTANCES, FOCAL, HEIGHT, HORIZON_ROW, MODEL_PATH, OBJECT_INSET, ROAD, STRIDE, WIDTH, RoadNet, find_edges

CAR, TERRAIN = 13, 9
CAMERA_HEIGHT = 1.3


def draw(left: float, right: float, beside: int = TERRAIN) -> np.ndarray:
  """Class scores for a straight road between two edges in m."""
  rows, columns = np.meshgrid((np.arange(HEIGHT // STRIDE) + 0.5) * STRIDE - 0.5, (np.arange(WIDTH // STRIDE) + 0.5) * STRIDE - 0.5, indexing="ij")
  below = rows - HORIZON_ROW
  distance = FOCAL * CAMERA_HEIGHT / np.maximum(below, 1e-3)
  y = (columns - WIDTH / 2) * distance / FOCAL
  scores = np.zeros((19, *rows.shape), dtype=np.float32)
  inside = np.minimum(y - left, right - y) * FOCAL / distance / STRIDE  # in cells, so that the edge is where it crosses 0
  scores[ROAD] = np.where(below > 0, np.clip(inside, -3.0, 3.0), -3.0)
  scores[beside] = np.maximum(scores[beside], 0.0)
  scores[beside][scores[ROAD] < 0] = 0.1
  return scores


class TestFindEdges(unittest.TestCase):
  def test_measures_a_road(self):
    edges = find_edges(draw(-3.0, 2.5), np.zeros(len(DISTANCES)), CAMERA_HEIGHT)
    near = (DISTANCES >= 8.0) & (DISTANCES <= 26.0)
    np.testing.assert_allclose(edges.left[near], -3.0, atol=0.4)
    np.testing.assert_allclose(edges.right[near], 2.5, atol=0.4)

  def test_keeps_clear_of_a_parked_car(self):
    straight = np.zeros(len(DISTANCES))
    kerb, car = (find_edges(draw(-3.0, 2.5, beside), straight, CAMERA_HEIGHT).right for beside in (TERRAIN, CAR))
    np.testing.assert_allclose((kerb - car)[2:], OBJECT_INSET, atol=1e-3)

  def test_an_edge_out_of_view_is_unknown(self):
    edges = find_edges(draw(-30.0, 30.0), np.zeros(len(DISTANCES)), CAMERA_HEIGHT)
    self.assertTrue(np.isnan(edges.left).all() and np.isnan(edges.right).all())

  def test_a_path_that_leaves_the_road_has_no_edges(self):
    edges = find_edges(draw(-3.0, 2.5), np.full(len(DISTANCES), 4.0), CAMERA_HEIGHT)
    self.assertTrue(np.isnan(edges.left).all() and np.isnan(edges.right).all())

  def test_tells_what_ends_the_road(self):
    for beside in (TERRAIN, CAR):
      scores = draw(-3.0, 2.5, beside)
      row = int((HORIZON_ROW + FOCAL * CAMERA_HEIGHT / 15.0) / STRIDE)
      scores[ROAD, :row] = -3.0
      scores[beside, :row] = 0.1
      edges = find_edges(scores, np.zeros(len(DISTANCES)), CAMERA_HEIGHT)
      self.assertTrue(8.0 <= edges.clear_to <= 18.0)
      self.assertEqual(edges.blocked_by_object, beside == CAR)
    self.assertEqual(find_edges(draw(-3.0, 2.5), np.zeros(len(DISTANCES)), CAMERA_HEIGHT).clear_to, DISTANCES[-1])

  def test_the_model_runs(self):
    net = RoadNet(MODEL_PATH)
    if not net.available:
      self.skipTest(net.fallback_reason)
    self.assertEqual(net.infer(np.zeros((HEIGHT, WIDTH, 3), np.uint8)).shape, (19, HEIGHT // STRIDE, WIDTH // STRIDE))


if __name__ == "__main__":
  unittest.main()
