"""YOLOX-Nano ONNX decode for pedestrians, cyclists, vehicles, and animals.

License: Apache-2.0 (Megvii YOLOX). Not AGPL.
"""
from __future__ import annotations

import hashlib
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

INPUT_SIZE = 416
COCO_PERSON = 0
COCO_BICYCLE = 1
COCO_CAR = 2
COCO_MOTORCYCLE = 3
COCO_BUS = 5
COCO_TRUCK = 7
COCO_ANIMALS = range(16, 24)  # dog to giraffe. There is no camel, but it takes most of them for a horse, a sheep or a dog
KEEP_CLASSES = {
  COCO_PERSON: "pedestrian",
  COCO_BICYCLE: "cyclist",
  COCO_CAR: "vehicle",
  COCO_MOTORCYCLE: "cyclist",
  COCO_BUS: "vehicle",
  COCO_TRUCK: "vehicle",
} | dict.fromkeys(COCO_ANIMALS, "animal")
DEFAULT_MODEL = Path(__file__).resolve().parents[3] / "modeld" / "models" / "heliora_yolox_nano.onnx"
MODEL_URL = "https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/yolox_nano.onnx"
MODEL_SHA256 = "c789161ed43c8269fcd4e67c67eeeb4e80c622da2eb296a20bc6007bd18a0b7d"


def ensure_model(path: Path = DEFAULT_MODEL) -> Path:
  """Download the Apache-2.0 YOLOX-Nano weights if they are not already present."""
  if path.exists() and path.stat().st_size > 1000:
    return path
  path.parent.mkdir(parents=True, exist_ok=True)
  tmp = path.with_suffix(".onnx.part")
  with urllib.request.urlopen(MODEL_URL, timeout=30) as response, tmp.open("wb") as out:
    while chunk := response.read(1024 * 1024):
      out.write(chunk)
  digest = hashlib.sha256(tmp.read_bytes()).hexdigest()
  if digest != MODEL_SHA256:
    tmp.unlink(missing_ok=True)
    raise RuntimeError(f"YOLOX-Nano SHA-256 mismatch: {digest}")
  tmp.replace(path)
  return path


@dataclass
class Detection:
  cls: str
  prob: float
  box: tuple[float, float, float, float]  # xyxy in original image pixels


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
  def __init__(self, model_path: str | Path | None = None, score_thr: float = 0.35):
    self.model_path = Path(model_path) if model_path else DEFAULT_MODEL
    self.score_thr = float(score_thr)
    self.session = None
    self.input_name = "images"
    self.available = False
    self.fallback_reason = ""
    self._load()

  def _load(self) -> None:
    if not self.model_path.exists():
      try:
        ensure_model(self.model_path)
      except Exception as exc:
        self.fallback_reason = f"missing model {self.model_path}: {exc}"
        return
    try:
      import importlib
      ort = importlib.import_module("onnxruntime")
    except Exception as exc:
      self.fallback_reason = f"onnxruntime unavailable: {exc}"
      return
    try:
      self.session = ort.InferenceSession(str(self.model_path), providers=["CPUExecutionProvider"])
      self.input_name = self.session.get_inputs()[0].name
      self.available = True
      self.fallback_reason = ""
    except Exception as exc:
      self.fallback_reason = f"failed to load YOLOX-Nano: {exc}"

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
        n = INPUT_SIZE // stride
        ys, xs = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
        grid = np.stack((xs, ys), axis=-1).reshape(-1, 2)
        grids.append(grid)
        strides.append(np.full((grid.shape[0], 1), float(stride)))
      grid = np.concatenate(grids, axis=0)
      stride = np.concatenate(strides, axis=0)
      if len(grid) == len(pred):
        pred[:, :2] = (pred[:, :2] + grid) * stride
        pred[:, 2:4] = np.exp(np.clip(pred[:, 2:4], -8.0, 8.0)) * stride
    # YOLOX ONNX export: [cx, cy, w, h, obj, cls...]
    boxes_cxcywh = pred[:, :4]
    obj = pred[:, 4]
    cls_scores = pred[:, 5:]
    cls_ids = np.argmax(cls_scores, axis=1)
    cls_prob = cls_scores[np.arange(len(cls_scores)), cls_ids]
    scores = obj * cls_prob
    keep_mask = scores >= self.score_thr
    boxes_cxcywh = boxes_cxcywh[keep_mask]
    scores = scores[keep_mask]
    cls_ids = cls_ids[keep_mask]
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
    for cls_id in np.unique(cls_ids):
      name = KEEP_CLASSES.get(int(cls_id))
      if name is None:
        continue
      idx = np.where(cls_ids == cls_id)[0]
      for j in _nms(xyxy[idx], scores[idx]):
        k = int(idx[j])
        detections.append(Detection(
          cls=name,
          prob=float(scores[k]),
          box=(float(xyxy[k, 0]), float(xyxy[k, 1]), float(xyxy[k, 2]), float(xyxy[k, 3])),
        ))
    detections.sort(key=lambda d: d.prob, reverse=True)
    return detections[:32]


def detector_status(model: YoloxNano | None = None) -> dict[str, Any]:
  model = model or YoloxNano()
  return {
    "available": model.available,
    "fallback_reason": model.fallback_reason,
    "model": str(model.model_path),
    "license": "Apache-2.0",
  }
