"""Road-camera traffic-light and stop-sign vision, fused with Tesla DAS CAN.

Uses the public sunnypilot speed-limit cutter + classifier (CC BY-NC-SA 4.0).
CAN stays primary when DAS reports a light or stop sign. Vision covers misses.
When the two disagree, the more cautious class wins. Inference is capped at 5 Hz
so cutter (~30 ms) plus up to five classifier crops stays inside a comma four
budget beside the driving model.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from openpilot.selfdrive.heliora.fsd_parity import TL_GREEN, TL_NONE, TL_RED, TL_YELLOW

MODELS = Path(__file__).resolve().parent / "models"
CUTTER_PATH = MODELS / "sunnypilot_sign_cutter.onnx"
CLASSIFIER_PATH = MODELS / "sunnypilot_sign_classifier.onnx"
CONTRACT_PATH = MODELS / "sunnypilot_sign_classifier.contract.json"
# Fine-tuned light/stop classifier (heliora/v5-train): same 160x160 crop input, six outputs.
FINETUNED_CLASSIFIER_PATH = MODELS / "heliora_traffic_lights.onnx"
FINETUNED_CLASSES = ["red", "amber", "green", "off", "stop", "give_way"]
FINETUNED_LABELS = {
  "red": "traffic_light_red",
  "amber": "traffic_light_amber",
  "green": "traffic_light_green",
  "off": "traffic_light_off",
  "stop": "other_sign:stop",
  "give_way": "other_sign:give_way",
}

DETECT_HZ = 5.0
CUTTER_SCORE = 0.30
MAX_BOXES = 5
BAND_W = 896
BAND_H = 288
CROP = 160
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

# Higher means more cautious for a longitudinal stop decision.
_LIGHT_RANK = {TL_NONE: 0, TL_GREEN: 1, TL_YELLOW: 2, TL_RED: 3}

CHRONOS_DROP_IN = False
CHRONOS_REASON = " ".join((
  "Chronos and Chronos 1.1 are sunnypilot modeld_v2 tinygrad pickles",
  "(driving_models_v27.json, Hugging Face sunnypilot/sunnypilot_models_v1, MIT).",
  "Heliora modeld loads comma driving_supercombo tinygrad safetensors, so Chronos",
  "is not a drop-in driving model. HelioraChronosDrivingModel stays OFF.",
))


@dataclass
class VisionLights:
  traffic_light: int = TL_NONE
  stop_sign: bool = False
  give_way: bool = False
  confidence: float = 0.0
  label: str = ""


def _softmax_label(logits: np.ndarray, classes: list[str]) -> tuple[str, float]:
  x = np.asarray(logits, dtype=np.float32).reshape(-1)
  x = x - float(np.max(x))
  e = np.exp(x)
  p = e / max(float(np.sum(e)), 1e-6)
  idx = int(np.argmax(p))
  name = classes[idx] if 0 <= idx < len(classes) else ""
  return name, float(p[idx])


def label_to_lights(label: str, confidence: float) -> VisionLights:
  out = VisionLights(confidence=confidence, label=label)
  if confidence < 0.45:
    return out
  if label.endswith("traffic_light_red"):
    out.traffic_light = TL_RED
  elif label.endswith("traffic_light_amber"):
    out.traffic_light = TL_YELLOW
  elif label.endswith("traffic_light_green"):
    out.traffic_light = TL_GREEN
  elif label.endswith("traffic_light_off"):
    out.traffic_light = TL_NONE
  elif label.endswith(":stop") or label == "other_sign:stop":
    out.stop_sign = True
  elif label.endswith("give_way"):
    out.give_way = True
  return out


def fuse_traffic_sources(
  can_light: int,
  vision_light: int,
  can_stop: bool,
  vision_stop: bool,
  can_give_way: bool = False,
  vision_give_way: bool = False,
) -> tuple[int, bool, bool]:
  """CAN primary when it reports a light; otherwise vision. Conflicts take the cautious class."""
  can_light = int(can_light or 0)
  vision_light = int(vision_light or 0)
  if can_light == TL_NONE:
    light = vision_light
  elif vision_light == TL_NONE:
    light = can_light
  elif _LIGHT_RANK.get(vision_light, 0) > _LIGHT_RANK.get(can_light, 0):
    light = vision_light
  else:
    light = can_light
  return light, bool(can_stop or vision_stop), bool(can_give_way or vision_give_way)


def _resize_rgb(img: np.ndarray, width: int, height: int) -> np.ndarray:
  # Nearest-neighbour keeps the daemon free of OpenCV.
  h, w = img.shape[:2]
  ys = (np.linspace(0, h - 1, height)).astype(np.int32)
  xs = (np.linspace(0, w - 1, width)).astype(np.int32)
  return img[ys][:, xs]


class LightVision:
  def __init__(self) -> None:
    self.ready = False
    self._cutter: Any = None
    self._classifier: Any = None
    self._classes: list[str] = []
    self._finetuned = False
    try:
      import onnxruntime as ort  # type: ignore[import-not-found]
      if not CUTTER_PATH.exists() or not CLASSIFIER_PATH.exists():
        return
      opts = ort.SessionOptions()
      opts.intra_op_num_threads = 1
      opts.inter_op_num_threads = 1
      providers = ["CPUExecutionProvider"]
      self._cutter = ort.InferenceSession(str(CUTTER_PATH), sess_options=opts, providers=providers)
      if FINETUNED_CLASSIFIER_PATH.exists():
        self._classifier = ort.InferenceSession(str(FINETUNED_CLASSIFIER_PATH), sess_options=opts, providers=providers)
        self._classes = list(FINETUNED_CLASSES)
        self._finetuned = True
      else:
        self._classifier = ort.InferenceSession(str(CLASSIFIER_PATH), sess_options=opts, providers=providers)
        contract = json.loads(CONTRACT_PATH.read_text())
        self._classes = list(contract["output"]["classes"])
      self.ready = True
    except Exception:
      self.ready = False

  def infer(self, rgb: np.ndarray) -> VisionLights:
    if not self.ready or rgb is None or rgb.ndim != 3:
      return VisionLights()
    frame_h, frame_w = rgb.shape[:2]
    scale = BAND_W / float(max(frame_w, 1))
    band_src_h = min(frame_h, int(round(BAND_H / scale)))
    band = _resize_rgb(rgb[:band_src_h], BAND_W, BAND_H).astype(np.float32) / 255.0
    inp = np.transpose(band, (2, 0, 1))[None, ...]
    out = self._cutter.run(None, {self._cutter.get_inputs()[0].name: inp})[0][0]
    heat, log_w, log_h, off_x, off_y = out
    boxes: list[tuple[float, float, float, float, float]] = []
    for y in range(1, heat.shape[0] - 1):
      for x in range(1, heat.shape[1] - 1):
        score = float(heat[y, x])
        if score < CUTTER_SCORE:
          continue
        if score < float(np.max(heat[y - 1:y + 2, x - 1:x + 2])):
          continue
        cx = (x + float(off_x[y, x])) * 8.0
        cy = (y + float(off_y[y, x])) * 8.0
        bw = float(np.exp(log_w[y, x]))
        bh = float(np.exp(log_h[y, x]))
        boxes.append((score, cx, cy, bw, bh))
    boxes.sort(reverse=True)
    best = VisionLights()
    frame_scale = frame_w / float(BAND_W)
    for _score, cx, cy, bw, bh in boxes[:MAX_BOXES]:
      x0 = int(max(0, (cx - bw / 2.0) * frame_scale))
      y0 = int(max(0, (cy - bh / 2.0) * frame_scale))
      x1 = int(min(frame_w, (cx + bw / 2.0) * frame_scale))
      y1 = int(min(frame_h, (cy + bh / 2.0) * frame_scale))
      if x1 - x0 < 2 or y1 - y0 < 2:
        continue
      crop = _resize_rgb(rgb[y0:y1, x0:x1], CROP, CROP).astype(np.float32) / 255.0
      crop = (crop - IMAGENET_MEAN) / IMAGENET_STD
      tensor = np.transpose(crop, (2, 0, 1))[None, ...].astype(np.float32)
      logits = self._classifier.run(None, {self._classifier.get_inputs()[0].name: tensor})[0]
      label, conf = _softmax_label(logits, self._classes)
      if self._finetuned:
        label = FINETUNED_LABELS.get(label, label)
      seen = label_to_lights(label, conf)
      if seen.traffic_light != TL_NONE and _LIGHT_RANK[seen.traffic_light] > _LIGHT_RANK[best.traffic_light]:
        best = seen
      elif seen.stop_sign and not best.stop_sign and best.traffic_light == TL_NONE:
        best = seen
      elif seen.give_way and not best.give_way and best.traffic_light == TL_NONE and not best.stop_sign:
        best = seen
      elif best.label == "" and seen.confidence > best.confidence:
        best = seen
    return best
