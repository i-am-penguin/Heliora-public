"""
Open-vocabulary teacher for evaluation and owner TeslaCam pseudo-labels.

Default teacher: Google OWLv2 base (Apache-2.0). Grounding DINO is also Apache-2.0
and can be swapped in later; this module keeps a single detect() API.
"""
from __future__ import annotations

from dataclasses import dataclass
import os

import numpy as np

QUERIES = [
  "a car",
  "a truck",
  "a bus",
  "a van",
  "a motorcycle",
  "a bicycle",
  "a pedestrian",
  "a person",
]

LABEL_MAP = {
  "a car": "vehicle",
  "a truck": "vehicle",
  "a bus": "vehicle",
  "a van": "vehicle",
  "a motorcycle": "motorcycle",
  "a bicycle": "motorcycle",
  "a pedestrian": "pedestrian",
  "a person": "pedestrian",
}

CLS_TO_COCO = {"pedestrian": 1, "motorcycle": 4, "vehicle": 3}


@dataclass
class TeacherBox:
  x1: float
  y1: float
  x2: float
  y2: float
  score: float
  cls_name: str
  query: str


def _iou(a: TeacherBox, b: TeacherBox) -> float:
  ix1, iy1 = max(a.x1, b.x1), max(a.y1, b.y1)
  ix2, iy2 = min(a.x2, b.x2), min(a.y2, b.y2)
  inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
  area_a = max(0.0, a.x2 - a.x1) * max(0.0, a.y2 - a.y1)
  area_b = max(0.0, b.x2 - b.x1) * max(0.0, b.y2 - b.y1)
  return inter / max(area_a + area_b - inter, 1e-6)


def nms_teacher(boxes: list[TeacherBox], iou_thr: float = 0.45) -> list[TeacherBox]:
  order = sorted(boxes, key=lambda b: b.score, reverse=True)
  keep: list[TeacherBox] = []
  for box in order:
    if all(_iou(box, k) <= iou_thr or box.cls_name != k.cls_name for k in keep):
      keep.append(box)
  return keep


class Owlv2Teacher:
  def __init__(self, model_dir: str = "/tmp/owlv2", score_thr: float = 0.30, max_side: int = 960) -> None:
    from transformers import Owlv2ForObjectDetection, Owlv2Processor
    self.score_thr = float(score_thr)
    self.max_side = int(max_side)
    src = model_dir if os.path.isdir(model_dir) else "google/owlv2-base-patch16-ensemble"
    self.processor = Owlv2Processor.from_pretrained(src)
    self.model = Owlv2ForObjectDetection.from_pretrained(src)
    self.model.eval()

  def detect(self, image_rgb: np.ndarray) -> list[TeacherBox]:
    import torch
    from PIL import Image

    if image_rgb.ndim == 2:
      image_rgb = np.stack([image_rgb] * 3, axis=-1)
    h, w = image_rgb.shape[:2]
    scale = 1.0
    work = image_rgb
    if max(h, w) > self.max_side:
      scale = self.max_side / float(max(h, w))
      nh, nw = int(round(h * scale)), int(round(w * scale))
      import cv2
      work = cv2.resize(image_rgb, (nw, nh))
    pil = Image.fromarray(work)
    texts = [QUERIES]
    inputs = self.processor(text=texts, images=pil, return_tensors="pt")
    with torch.no_grad():
      outputs = self.model(**inputs)
    target = torch.tensor([pil.size[::-1]])
    result = self.processor.post_process_grounded_object_detection(
      outputs=outputs, target_sizes=target, threshold=self.score_thr, text_labels=texts,
    )[0]
    boxes: list[TeacherBox] = []
    img_area = float(w * h)
    for box, score, query in zip(result["boxes"], result["scores"], result["text_labels"]):
      x1, y1, x2, y2 = [float(v) / scale for v in box.tolist()]
      x1, y1 = max(0.0, x1), max(0.0, y1)
      x2, y2 = min(float(w - 1), x2), min(float(h - 1), y2)
      bw, bh = x2 - x1, y2 - y1
      if bw < 8 or bh < 8:
        continue
      if (bw * bh) / img_area > 0.45:
        continue
      # Drop ego-body slivers that hug the repeater image edge
      if (x1 <= 4 or x2 >= w - 5) and bh > 0.35 * h and bw < 0.18 * w:
        continue
      cls = LABEL_MAP.get(str(query))
      if cls is None:
        continue
      boxes.append(TeacherBox(x1, y1, x2, y2, float(score), cls, str(query)))
    return nms_teacher(boxes, iou_thr=0.40)
