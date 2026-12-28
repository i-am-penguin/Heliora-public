"""YOLOX-Nano for pedestrians, cyclists, vehicles, animals, and debris.

License: Apache-2.0 (Megvii YOLOX). Not AGPL.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

INPUT_SIZE = 416
VIEW_W, VIEW_H = 640, 256
COCO_PERSON = 0
COCO_BICYCLE = 1
COCO_CAR = 2
COCO_MOTORCYCLE = 3
COCO_BUS = 5
COCO_TRUCK = 7
COCO_ANIMALS = range(16, 24)  # dog to giraffe
# Added to the 80 COCO classes by tools/heliora_object_det
CAMEL = 80
DEBRIS = 81
KEEP_CLASSES = {
  COCO_PERSON: "pedestrian",
  COCO_BICYCLE: "cyclist",
  COCO_CAR: "vehicle",
  COCO_MOTORCYCLE: "cyclist",
  COCO_BUS: "vehicle",
  COCO_TRUCK: "vehicle",
  CAMEL: "animal",
  DEBRIS: "debris",
} | dict.fromkeys(COCO_ANIMALS, "animal")
DEFAULT_MODEL = Path(__file__).resolve().parents[3] / "heliora" / "models" / "heliora_objects.onnx"
COMPILED_MODEL = Path(__file__).resolve().parents[3] / "modeld" / "models" / "heliora_objects_tinygrad.safetensors"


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


class TinygradSession:
  """The model compiled like the driving model, with the one onnxruntime call that is used here. The comma has no onnxruntime."""

  def __init__(self, name: str):
    from tinygrad.tensor import Tensor
    from openpilot.selfdrive.modeld.helpers import load_model
    artifact = load_model(name)
    self._run = artifact["run"]
    ((self._input, (shape, dtype, device)),) = artifact["input_specs"].items()
    self._host = np.zeros(shape, dtype=dtype)
    self._host_buffer = Tensor(self._host, device="NPY")._buffer()
    self._tensor = Tensor(self._host, device=device).contiguous().realize()
    self._outputs = {k: Tensor(np.zeros(s, dtype=t), device=d).contiguous().realize() for k, (s, t, d) in artifact["output_specs"].items()}

  def run(self, _names, inputs: dict[str, np.ndarray]) -> list[np.ndarray]:
    self._host[:] = next(iter(inputs.values()))
    self._tensor._buffer().copy_from(self._host_buffer)
    self._run(output_buffers=self._outputs, **{self._input: self._tensor})
    return [out.numpy() for out in self._outputs.values()]


class YoloxNano:
  input_h = input_w = INPUT_SIZE

  def __init__(self, model_path: str | Path | None = None, score_thr: float = 0.35):
    self.model_path = Path(model_path) if model_path else DEFAULT_MODEL
    self.score_thr = float(score_thr)
    self.session: Any = None
    self.input_name = "images"
    self.available = False
    self.fallback_reason = ""
    self._load()

  def _load(self) -> None:
    try:
      if self.model_path == DEFAULT_MODEL and COMPILED_MODEL.exists():
        self.session = TinygradSession(DEFAULT_MODEL.stem)
      elif self.model_path.exists():
        import importlib
        ort = importlib.import_module("onnxruntime")
        self.session = ort.InferenceSession(str(self.model_path), providers=["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name
      else:
        self.fallback_reason = f"missing model {self.model_path.name}"
        return
      self.available = True
    except Exception as exc:
      self.fallback_reason = f"object detector failed to load: {exc}"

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
    pred = pred[pred[:, 4] >= self.score_thr]
    boxes_cxcywh, cls_scores = pred[:, :4], pred[:, 5:]
    groups = {n: [c for c, m in KEEP_CLASSES.items() if m == n and c < cls_scores.shape[1]] for n in dict.fromkeys(KEEP_CLASSES.values())}
    groups = {n: ids for n, ids in groups.items() if ids}
    # A camel that is half a horse and half a cow is an animal for sure, so the classes of one kind count together.
    kinds = np.stack([1.0 - np.prod(1.0 - cls_scores[:, ids], axis=1) for ids in groups.values()], axis=1)
    best = np.argmax(kinds, axis=1)
    sure = kinds[np.arange(len(kinds)), best]
    scores = pred[:, 4] * sure
    names = np.array(list(groups))[best]
    cls_ids = np.array([ids[int(np.argmax(c[ids]))] for c, ids in zip(cls_scores, (groups[n] for n in names), strict=True)], dtype=int)
    others = [c for c in range(cls_scores.shape[1]) if c not in KEEP_CLASSES]
    keep_mask = scores >= self.score_thr
    if others:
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
SURE_SCORE = {"pedestrian": 0.40, "cyclist": 0.30, "vehicle": 0.55, "animal": 0.25, "debris": 0.55}


class ObjectNet(YoloxNano):
  """Takes the views from views.py as they are."""
  input_h, input_w = VIEW_H, VIEW_W

  def __init__(self, model_path: str | Path | None = None, score_thr: float = 0.2):
    super().__init__(model_path, score_thr)

  def infer(self, image_bgr: np.ndarray) -> list[Detection]:
    if not self.available:
      return []
    blob = image_bgr.astype(np.float32).transpose(2, 0, 1)[None]
    out = self.session.run(None, {self.input_name: blob})[0]
    # Exported as 1 x channels x boxes, see export() in tools/heliora_object_det/train_objects.py
    found = self.decode(out.transpose(0, 2, 1), 1.0, 0, 0, self.input_w, self.input_h)
    for det in found:
      det.prob = float(np.interp(det.prob, (0.0, SURE_SCORE[det.cls], 1.0), (0.0, PLANNER_PROB, 1.0)))
    return found


def detector_status(model: YoloxNano | None = None) -> dict[str, Any]:
  model = model or ObjectNet()
  return {
    "available": model.available,
    "fallback_reason": model.fallback_reason,
    "model": str(model.model_path),
    "license": "Apache-2.0",
  }
