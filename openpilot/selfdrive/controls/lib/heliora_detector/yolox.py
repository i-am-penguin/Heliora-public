"""YOLOX-Nano for pedestrians, cyclists, vehicles, animals, and debris.

License: Apache-2.0 (Megvii YOLOX). Not AGPL.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from openpilot.selfdrive.heliora import vision_runtime

INPUT_SIZE = 416
VIEW_W, VIEW_H = 640, 256
COCO_PERSON = 0
COCO_BICYCLE = 1
COCO_CAR = 2
COCO_MOTORCYCLE = 3
COCO_BUS = 5
COCO_TRUCK = 7
COCO_STOP_SIGN = 11
COCO_ANIMALS = range(16, 24)  # dog to giraffe
KEEP_CLASSES = {
  COCO_PERSON: "pedestrian",
  COCO_BICYCLE: "cyclist",
  COCO_CAR: "vehicle",
  COCO_MOTORCYCLE: "cyclist",
  COCO_BUS: "vehicle",
  COCO_TRUCK: "vehicle",
} | dict.fromkeys(COCO_ANIMALS, "animal")
# Anything else that COCO knows is debris when it lies on a road, except what flies, floats, runs on rails or stands at the roadside
# (plane, train, boat, lights, hydrant, signs, meters, bench, bird, cat, kite).
DEBRIS_CLASSES = dict.fromkeys(set(range(80)) - set(KEEP_CLASSES) - {4, 6, 8, 9, 10, 11, 12, 13, 14, 15, 33}, "debris")
DEFAULT_MODEL = Path(__file__).resolve().parents[3] / "heliora" / "models" / "heliora_objects.onnx"


@dataclass
class Detection:
  cls: str
  prob: float
  box: tuple[float, float, float, float]  # xyxy in original image pixels
  coco_class: int = -1  # what the model called it


def letterbox(image: np.ndarray, size: int = INPUT_SIZE) -> tuple[np.ndarray, float, tuple[int, int]]:
  h, w = image.shape[:2]
  scale = min(size / h, size / w)
  nh, nw = int(round(h * scale)), int(round(w * scale))
  ys = (np.linspace(0, h - 1, nh)).astype(np.int32)
  xs = (np.linspace(0, w - 1, nw)).astype(np.int32)
  resized = image[ys][:, xs]
  canvas = np.full((size, size, 3), 114, dtype=np.uint8)
  top = (size - nh) // 2
  left = (size - nw) // 2
  canvas[top:top + nh, left:left + nw] = resized
  return canvas, scale, (left, top)


def _nms(boxes: np.ndarray, scores: np.ndarray, iou_thr: float = 0.45) -> list[int]:
  if len(boxes) == 0:
    return []
  x1, y1, x2, y2 = boxes.T
  areas = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
  order = scores.argsort()[::-1]
  keep: list[int] = []
  while order.size:
    i = int(order[0])
    keep.append(i)
    if order.size == 1:
      break
    xx1 = np.maximum(x1[i], x1[order[1:]])
    yy1 = np.maximum(y1[i], y1[order[1:]])
    xx2 = np.minimum(x2[i], x2[order[1:]])
    yy2 = np.minimum(y2[i], y2[order[1:]])
    inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
    iou = inter / np.maximum(1e-6, areas[i] + areas[order[1:]] - inter)
    order = order[1:][iou <= iou_thr]
  return keep


class YoloxNano:
  input_h = input_w = INPUT_SIZE
  hz = 5.0  # looks a second, see vision_runtime.py

  def __init__(self, model_path: str | Path | None = None, score_thr: float = 0.35):
    self.model_path = Path(model_path) if model_path else DEFAULT_MODEL
    self.score_thr = float(score_thr)
    self.session: Any = None
    self.input_name = "images"
    self.available = False
    self.fallback_reason = ""
    self._load()

  def _load(self) -> None:
    # Only ever on the CPU: the driving models leave about 5 ms of each 50 ms frame on the comma's GPU, and this needs more
    try:
      self.session = vision_runtime.load(self.model_path, self.hz)
      self.input_name = self.session.input_name
      self.available = True
    except Exception as exc:
      self.fallback_reason = f"object detector failed to load: {exc}"

  def due(self) -> bool:
    """Whether to take a look now. False while there is no time for it next to the driving software."""
    return self.available and self.session.due()

  @property
  def paused_for(self) -> str:
    return self.session.paused_for if self.available else ""

  def infer(self, image_bgr: np.ndarray) -> list[Detection]:
    if not self.available or self.session is None:
      return []
    canvas, scale, (pad_x, pad_y) = letterbox(image_bgr, INPUT_SIZE)
    blob = canvas.astype(np.float32).transpose(2, 0, 1)[None]
    out = self.session.run(None, {self.input_name: blob})[0]
    if not isinstance(out, np.ndarray):
      return []
    return self.decode(out, scale, pad_x, pad_y, image_bgr.shape[1], image_bgr.shape[0])

  def decode(self, raw: np.ndarray, scale: float, pad_x: int, pad_y: int,
             image_w: int, image_h: int) -> list[Detection]:
    return self.decode_classes(raw, scale, pad_x, pad_y, image_w, image_h, KEEP_CLASSES)

  def decode_classes(self, raw: np.ndarray, scale: float, pad_x: int, pad_y: int,
                     image_w: int, image_h: int, keep: dict[int, str], least: float | None = None) -> list[Detection]:
    """``least`` asks for everything with at least that score, even where another class is more likely."""
    score_thr = self.score_thr if least is None else least
    pred = np.asarray(raw)
    if pred.ndim == 3:
      pred = pred[0]
    if pred.size == 0:
      return []
    pred = pred.copy()
    # Official YOLOX ONNX export is undecoded grid output. Some exports are
    # already in pixel cxcywh; detect that from the coordinate range.
    if float(np.nanmax(np.abs(pred[:, :4]))) < 16.0:
      grids = []
      strides = []
      for stride in (8, 16, 32):
        ys, xs = np.meshgrid(np.arange(self.input_h // stride), np.arange(self.input_w // stride), indexing="ij")
        grid = np.stack((xs, ys), axis=-1).reshape(-1, 2)
        grids.append(grid)
        strides.append(np.full((grid.shape[0], 1), float(stride)))
      grid = np.concatenate(grids, axis=0)
      stride = np.concatenate(strides, axis=0)
      if len(grid) == len(pred):
        pred[:, :2] = (pred[:, :2] + grid) * stride
        pred[:, 2:4] = np.exp(np.clip(pred[:, 2:4], -8.0, 8.0)) * stride
    # YOLOX ONNX export: [cx, cy, w, h, obj, cls...]
    pred = pred[pred[:, 4] >= score_thr]
    boxes_cxcywh, cls_scores = pred[:, :4], pred[:, 5:]
    groups = {n: [c for c, m in keep.items() if m == n and c < cls_scores.shape[1]] for n in dict.fromkeys(keep.values())}
    groups = {n: ids for n, ids in groups.items() if ids}
    # An animal that is half a horse and half a cow is an animal for sure, so the classes of one kind count together.
    kinds = np.stack([1.0 - np.prod(1.0 - cls_scores[:, ids], axis=1) for ids in groups.values()], axis=1)
    best = np.argmax(kinds, axis=1)
    sure = kinds[np.arange(len(kinds)), best]
    scores = pred[:, 4] * sure
    names = np.array(list(groups))[best]
    cls_ids = np.array([ids[int(np.argmax(c[ids]))] for c, ids in zip(cls_scores, (groups[n] for n in names), strict=True)], dtype=int)
    others = [c for c in range(cls_scores.shape[1]) if c not in keep]
    keep_mask = scores >= score_thr
    if others and least is None:
      keep_mask &= sure >= cls_scores[:, others].max(axis=1)
    boxes_cxcywh, scores, cls_ids, names = (v[keep_mask] for v in (boxes_cxcywh, scores, cls_ids, names))
    if len(scores) == 0:
      return []
    xyxy = np.zeros_like(boxes_cxcywh)
    xyxy[:, 0] = boxes_cxcywh[:, 0] - boxes_cxcywh[:, 2] / 2
    xyxy[:, 1] = boxes_cxcywh[:, 1] - boxes_cxcywh[:, 3] / 2
    xyxy[:, 2] = boxes_cxcywh[:, 0] + boxes_cxcywh[:, 2] / 2
    xyxy[:, 3] = boxes_cxcywh[:, 1] + boxes_cxcywh[:, 3] / 2
    # undo letterbox
    xyxy[:, [0, 2]] = (xyxy[:, [0, 2]] - pad_x) / max(scale, 1e-6)
    xyxy[:, [1, 3]] = (xyxy[:, [1, 3]] - pad_y) / max(scale, 1e-6)
    xyxy[:, [0, 2]] = np.clip(xyxy[:, [0, 2]], 0, image_w - 1)
    xyxy[:, [1, 3]] = np.clip(xyxy[:, [1, 3]], 0, image_h - 1)

    detections: list[Detection] = []
    for name in sorted(set(names)):  # together, so that one van is not both a car and a truck
      idx = np.where(names == name)[0]
      for j in _nms(xyxy[idx], scores[idx]):
        k = int(idx[j])
        detections.append(Detection(
          cls=str(name),
          prob=float(scores[k]),
          box=(float(xyxy[k, 0]), float(xyxy[k, 1]), float(xyxy[k, 2]), float(xyxy[k, 3])),
          coco_class=int(cls_ids[k]),
        ))
    detections.sort(key=lambda d: d.prob, reverse=True)
    return detections[:32]


# The planner acts on tracks from PLANNER_PROB on. The scores of the model are not equally honest for every class: at these ones it was
# about as rarely wrong in recorded drives, so they are published as PLANNER_PROB. See tools/heliora_object_det/README.md.
PLANNER_PROB = 0.55
MAYBE_SCORE = 0.02
BUS_SCORE = 0.3
SURE_SCORE = {"pedestrian": 0.35, "cyclist": 0.30, "vehicle": 0.55, "animal": 0.25, "debris": 0.15}


def _inside(a: tuple, b: tuple) -> float:
  """The share of box a that is in box b."""
  w, h = min(a[2], b[2]) - max(a[0], b[0]), min(a[3], b[3]) - max(a[1], b[1])
  return max(w, 0.0) * max(h, 0.0) / max((a[2] - a[0]) * (a[3] - a[1]), 1e-6)


def _rides_in(person: Detection, vehicle: Detection) -> bool:
  """Somebody seen through the window of a vehicle. Whoever stands in front of it has their feet lower than that."""
  if (person.cls, vehicle.cls) != ("pedestrian", "vehicle") or _inside(person.box, vehicle.box) < 0.8:
    return False
  return vehicle.box[3] - person.box[3] > 0.2 * (vehicle.box[3] - vehicle.box[1])


class ObjectNet(YoloxNano):
  """Takes the views from views.py as they are. YOLOX-Nano as Megvii published it, see tools/heliora_object_det/README.md."""
  input_h, input_w = VIEW_H, VIEW_W
  hz = 10.0

  def __init__(self, model_path: str | Path | None = None, score_thr: float = 0.1):
    super().__init__(model_path, score_thr)

  def infer(self, image_bgr: np.ndarray) -> list[Detection]:
    return self.look(image_bgr)[0]

  def look(self, image_bgr: np.ndarray) -> tuple[list[Detection], list[Detection]]:
    """Road users, animals and debris, and apart from them the signs: "stop_sign", or "maybe_sign" with a very low score,
    and every "bus", because a school bus carries a stop sign.

    COCO has no give way sign, but the model takes one for a bad stop sign. The shape of a "maybe_sign" tells, see stop_signs.py.
    """
    if not self.available:
      return [], []
    blob = image_bgr.astype(np.float32).transpose(2, 0, 1)[None]
    out = self.session.run(None, {self.input_name: blob})[0]
    found = self.decode(out, 1.0, 0, 0, self.input_w, self.input_h)
    found = [d for d in found if not any(_rides_in(d, v) for v in found)]
    # A bag that somebody carries is no debris
    seen = self.decode_classes(out, 1.0, 0, 0, self.input_w, self.input_h, DEBRIS_CLASSES)
    found += [d for d in seen if not any(_inside(d.box, f.box) > 0.5 for f in found)]
    for det in found:
      det.prob = float(np.interp(det.prob, (0.0, SURE_SCORE[det.cls], 1.0), (0.0, PLANNER_PROB, 1.0)))
    size = self.input_w, self.input_h
    signs = self.decode_classes(out, 1.0, 0, 0, *size, {COCO_STOP_SIGN: "stop_sign"})
    signs += self.decode_classes(out, 1.0, 0, 0, *size, {COCO_STOP_SIGN: "maybe_sign"}, MAYBE_SCORE)
    signs += self.decode_classes(out, 1.0, 0, 0, *size, {COCO_BUS: "bus"}, BUS_SCORE)
    return found, signs


def detector_status(model: YoloxNano | None = None) -> dict[str, Any]:
  model = model or ObjectNet()
  return {
    "available": model.available,
    "fallback_reason": model.fallback_reason,
    "model": str(model.model_path),
    "license": "Apache-2.0",
  }
