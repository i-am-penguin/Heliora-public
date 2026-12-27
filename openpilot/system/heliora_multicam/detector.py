"""
Compact side/rear detector for Tesla HW4 repeater, pillar, and rear cameras.

Production model: YOLOX-Nano (Apache-2.0, Megvii), optionally Heliora-fine-tuned.
Runtimes: ONNX Runtime (CPU/bench), TensorRT on the tap-box Jetson (via export_onnx_trt).

COCO classes kept for driving:
  person -> pedestrian
  bicycle, motorcycle -> motorcycle
  car, bus, truck -> vehicle
"""
from __future__ import annotations

from dataclasses import dataclass
import os
import time
from collections.abc import Iterable

import numpy as np

from openpilot.system.heliora_multicam.perception import RawBBoxDetection

YOLOX_INPUT = 416
YOLOX_STRIDES = (8, 16, 32)
COCO_KEEP = {
  0: "pedestrian",
  1: "motorcycle",
  2: "vehicle",
  3: "motorcycle",
  5: "vehicle",
  7: "vehicle",
}

DEFAULT_ONNX = os.path.join(os.path.dirname(__file__), "models", "heliora_yolox_nano.onnx")
FALLBACK_ONNX = os.path.join(os.path.dirname(__file__), "models", "yolox_nano.onnx")


def default_onnx_path() -> str:
  if os.path.isfile(DEFAULT_ONNX):
    return DEFAULT_ONNX
  return FALLBACK_ONNX


def _letterbox(img: np.ndarray, size: int = YOLOX_INPUT) -> tuple[np.ndarray, float]:
  h, w = img.shape[:2]
  scale = min(size / h, size / w)
  nh, nw = int(round(h * scale)), int(round(w * scale))
  resized = img
  if (nh, nw) != (h, w):
    # Nearest-neighbor is dependency-free and adequate at 416.
    ys = (np.linspace(0, h - 1, nh)).astype(np.int32)
    xs = (np.linspace(0, w - 1, nw)).astype(np.int32)
    resized = img[ys][:, xs]
  canvas = np.full((size, size, 3), 114, dtype=np.uint8)
  canvas[:nh, :nw] = resized
  return canvas, scale


def preprocess_bgr(img: np.ndarray, size: int = YOLOX_INPUT) -> tuple[np.ndarray, float]:
  if img.ndim == 2:
    img = np.stack([img, img, img], axis=-1)
  if img.shape[2] == 4:
    img = img[:, :, :3]
  canvas, scale = _letterbox(img, size)
  # YOLOX ONNX export expects BGR CHW float32, no mean/std (post-0.1.1rc0).
  blob = canvas.astype(np.float32).transpose(2, 0, 1)[None]
  return blob, scale


def _grids(size: int = YOLOX_INPUT) -> tuple[np.ndarray, np.ndarray]:
  grids = []
  strides = []
  for stride in YOLOX_STRIDES:
    hsize = size // stride
    wsize = size // stride
    xv, yv = np.meshgrid(np.arange(wsize), np.arange(hsize))
    grid = np.stack((xv, yv), 2).reshape(-1, 2)
    grids.append(grid)
    strides.append(np.full((grid.shape[0], 1), stride, dtype=np.float32))
  return np.concatenate(grids, 0).astype(np.float32), np.concatenate(strides, 0)


_GRID, _STRIDE = _grids()


def decode_yolox(output: np.ndarray, size: int = YOLOX_INPUT) -> np.ndarray:
  """Decode raw YOLOX [N, 85] predictions into cx, cy, w, h, obj, cls..."""
  pred = np.array(output, dtype=np.float32, copy=True)
  if pred.ndim == 3:
    pred = pred[0]
  grid, stride = (_GRID, _STRIDE) if size == YOLOX_INPUT else _grids(size)
  pred[:, :2] = (pred[:, :2] + grid) * stride
  pred[:, 2:4] = np.exp(pred[:, 2:4]) * stride
  return pred


def nms(boxes: np.ndarray, scores: np.ndarray, iou_thr: float = 0.45) -> list[int]:
  if len(boxes) == 0:
    return []
  x1, y1, x2, y2 = boxes.T
  areas = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
  order = scores.argsort()[::-1]
  keep: list[int] = []
  while order.size > 0:
    i = int(order[0])
    keep.append(i)
    if order.size == 1:
      break
    xx1 = np.maximum(x1[i], x1[order[1:]])
    yy1 = np.maximum(y1[i], y1[order[1:]])
    xx2 = np.minimum(x2[i], x2[order[1:]])
    yy2 = np.minimum(y2[i], y2[order[1:]])
    inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
    iou = inter / np.maximum(areas[i] + areas[order[1:]] - inter, 1e-6)
    order = order[1:][iou <= iou_thr]
  return keep


def postprocess(
  pred: np.ndarray,
  scale: float,
  orig_w: int,
  orig_h: int,
  cam_id: int,
  conf_thr: float = 0.30,
  iou_thr: float = 0.45,
) -> list[RawBBoxDetection]:
  decoded = decode_yolox(pred)
  obj = decoded[:, 4:5]
  cls = decoded[:, 5:]
  cls_ids = np.argmax(cls, axis=1)
  cls_scores = cls[np.arange(len(cls)), cls_ids]
  scores = (obj[:, 0] * cls_scores)
  keep_mask = scores >= conf_thr
  dets: list[RawBBoxDetection] = []
  if not np.any(keep_mask):
    return dets

  boxes_cxcywh = decoded[keep_mask, :4]
  scores_k = scores[keep_mask]
  cls_k = cls_ids[keep_mask]
  boxes = np.stack([
    boxes_cxcywh[:, 0] - boxes_cxcywh[:, 2] / 2.0,
    boxes_cxcywh[:, 1] - boxes_cxcywh[:, 3] / 2.0,
    boxes_cxcywh[:, 0] + boxes_cxcywh[:, 2] / 2.0,
    boxes_cxcywh[:, 1] + boxes_cxcywh[:, 3] / 2.0,
  ], axis=1)
  boxes /= max(scale, 1e-6)
  boxes[:, [0, 2]] = np.clip(boxes[:, [0, 2]], 0, orig_w - 1)
  boxes[:, [1, 3]] = np.clip(boxes[:, [1, 3]], 0, orig_h - 1)

  for cid in np.unique(cls_k):
    coco_id = int(cid)
    name = COCO_KEEP.get(coco_id)
    if name is None:
      continue
    idx = np.where(cls_k == cid)[0]
    kept = nms(boxes[idx], scores_k[idx], iou_thr)
    for j in kept:
      x1, y1, x2, y2 = boxes[idx[j]]
      if (x2 - x1) < 4 or (y2 - y1) < 4:
        continue
      dets.append(RawBBoxDetection(
        cam_id=int(cam_id),
        x1=float(x1), y1=float(y1), x2=float(x2), y2=float(y2),
        score=float(scores_k[idx[j]]),
        cls_name=name,
      ))
  dets.sort(key=lambda d: d.score, reverse=True)
  return dets


class YoloxNanoDetector:
  """ONNX Runtime YOLOX-Nano detector. Safe to construct without a model (returns [])."""

  def __init__(self, onnx_path: str | None = None, conf_thr: float = 0.30) -> None:
    self.onnx_path = onnx_path or default_onnx_path()
    self.conf_thr = float(conf_thr)
    self.session = None
    self.input_name = "images"
    self.last_latency_ms = 0.0
    if os.path.isfile(self.onnx_path):
      try:
        import onnxruntime as ort
        so = ort.SessionOptions()
        so.intra_op_num_threads = max(1, (os.cpu_count() or 2) // 2)
        self.session = ort.InferenceSession(self.onnx_path, sess_options=so, providers=["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name
      except Exception:
        self.session = None

  @property
  def available(self) -> bool:
    return self.session is not None

  def detect(self, img: np.ndarray, cam_id: int) -> list[RawBBoxDetection]:
    if self.session is None or img is None or img.size == 0:
      return []
    h, w = img.shape[:2]
    blob, scale = preprocess_bgr(img)
    t0 = time.perf_counter()
    out = self.session.run(None, {self.input_name: blob})[0]
    self.last_latency_ms = (time.perf_counter() - t0) * 1000.0
    if not isinstance(out, np.ndarray):
      return []
    return postprocess(out, scale, w, h, cam_id, conf_thr=self.conf_thr)

  def detect_batch(self, frames: Iterable[tuple[int, np.ndarray]]) -> list[RawBBoxDetection]:
    dets: list[RawBBoxDetection] = []
    for cam_id, img in frames:
      dets.extend(self.detect(img, cam_id))
    return dets


@dataclass
class DetectorBenchmark:
  model_path: str
  runs: int
  mean_ms: float
  p95_ms: float
  cameras: int
  estimated_5cam_ms: float


def benchmark_detector(detector: YoloxNanoDetector, img: np.ndarray, runs: int = 20, cameras: int = 5) -> DetectorBenchmark:
  times = []
  for _ in range(max(3, runs)):
    detector.detect(img, cam_id=4)
    times.append(detector.last_latency_ms)
  arr = np.array(times[2:] or times, dtype=np.float64)
  mean_ms = float(arr.mean()) if arr.size else 0.0
  p95 = float(np.percentile(arr, 95)) if arr.size else 0.0
  return DetectorBenchmark(
    model_path=detector.onnx_path,
    runs=int(arr.size),
    mean_ms=mean_ms,
    p95_ms=p95,
    cameras=cameras,
    estimated_5cam_ms=mean_ms * cameras,
  )
