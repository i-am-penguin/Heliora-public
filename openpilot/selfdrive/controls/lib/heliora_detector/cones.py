"""Traffic cones and barrels, from LibreYOLO26 nano as its authors published it for the 365 classes of Objects365.

License: Apache-2.0, see heliora/models/LICENSE.libreyolo26-obj365. Nothing was trained here. heliora_cones.onnx is the
published weights exported at the size of our views, see tools/heliora_object_det/export_cones.py for how and evaluate_cones.py for how well it sees.
"""
from __future__ import annotations

import math
import time
from pathlib import Path

import numpy as np

from openpilot.selfdrive.controls.lib.heliora_detector.tracker import FAST_V
from openpilot.selfdrive.controls.lib.heliora_detector.views import FAR, NEAR, View
from openpilot.selfdrive.controls.lib.heliora_detector.yolox import PLANNER_PROB, VIEW_H, VIEW_W, Detection, YoloxNano, _nms

MODEL = Path(__file__).resolve().parents[3] / "heliora" / "models" / "heliora_cones.onnx"
CONE_MODEL_NAME = "heliora-cones-libreyolo26n"  # in the messages that come from a look for cones
CONE_CLASSES = [48, 66]  # "Barrel/bucket" and "Traffic cone"
# The score from which a box counts, per view: below it, boxes on nothing get more common than 2 in 1,000 looks.
SURE_SCORE = {FAR.name: 0.10, NEAR.name: 0.20}
MIN_SCORE = 0.08
NEAR_CONES_S = 5.0  # after the last one
IDLE_INTERVAL_S = 0.95


class ConeNet(YoloxNano):
  input_h, input_w = VIEW_H, VIEW_W
  hz = 2.0  # near cones. Elsewhere half of that, to leave the time to the network that looks for people

  def __init__(self, model_path: str | Path | None = None):
    self.turn = 0
    self.looked_t = self.seen_t = -math.inf
    super().__init__(model_path or MODEL, MIN_SCORE)

  def due(self) -> bool:
    now = time.monotonic()
    return super().due() and (now - self.seen_t < NEAR_CONES_S or now - self.looked_t > IDLE_INTERVAL_S)

  def next_view(self, v_ego: float) -> View:
    """Mostly far ahead when driving fast, where the near view would show cones too late."""
    self.turn += 1
    return NEAR if self.turn % (4 if v_ego > FAST_V else 2) == 0 else FAR

  def find(self, image_bgr: np.ndarray, view: View) -> list[Detection]:
    """``image_bgr`` is the view as cut_view() makes it."""
    if not self.available:
      return []
    self.looked_t = time.monotonic()
    blob = image_bgr[:, :, ::-1].astype(np.float32).transpose(2, 0, 1)[None] / 255.0
    boxes, scores = (out[0] for out in self.session.run(None, {self.input_name: blob}))
    if boxes.shape[0] == 4:
      boxes = boxes.T
    if scores.shape[0] != boxes.shape[0]:
      scores = scores.T
    best = scores[:, CONE_CLASSES].max(axis=1)
    sure = best >= MIN_SCORE
    boxes, best = boxes[sure], best[sure]
    found = []
    for i in _nms(boxes, best):
      x1, y1, x2, y2 = (float(v) for v in boxes[i])
      found.append(Detection("cone", float(np.interp(best[i], (0.0, SURE_SCORE[view.name], 1.0), (0.0, PLANNER_PROB, 1.0))), (x1, y1, x2, y2)))
    if any(det.prob > PLANNER_PROB for det in found):
      self.seen_t = self.looked_t
    return found
