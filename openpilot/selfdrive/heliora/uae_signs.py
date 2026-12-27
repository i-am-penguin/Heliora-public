"""
Heliora UAE Camera-Based Traffic Sign Recognition & CAN/Camera/Map Speed-Limit Fusion.

Pure-Python + NumPy runtime module (no cereal/GPU required for unit tests or simulation;
uses onnxruntime when available on comma four QCS8550 or PC).

Supported UAE sign classes:
  * Bilingual Arabic/English circular speed limits (30..160 km/h, incl. Eastern Arabic ٠١٢٣٤٥٦٧٨٩)
  * Variable Message Sign (VMS) overhead gantry speeds & Abu Dhabi/Dubai 80 km/h fog limit gantries
  * Bilingual school zones (incl. Dubai 30 km/h school zone effective 1 Mar 2027)
  * No-overtaking, roundabout ahead, give way, stop, no-lane-change, Salik/Darb toll gates, tunnels
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from collections.abc import Iterable, Sequence

import numpy as np


# Eastern Arabic (Arabic-Indic) and Persian/Urdu digit translation table
_ARABIC_DIGIT_MAP = str.maketrans(
  "٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹",
  "01234567890123456789",
)

# Valid posted speed limits on UAE roads (km/h)
VALID_UAE_SPEEDS_KPH = frozenset({
  20, 25, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120, 130, 140, 160,
})


class UAESignClass(StrEnum):
  SPEED_30 = "speed_30"
  SPEED_40 = "speed_40"
  SPEED_50 = "speed_50"
  SPEED_60 = "speed_60"
  SPEED_70 = "speed_70"
  SPEED_80 = "speed_80"
  SPEED_90 = "speed_90"
  SPEED_100 = "speed_100"
  SPEED_110 = "speed_110"
  SPEED_120 = "speed_120"
  SPEED_130 = "speed_130"
  SPEED_140 = "speed_140"
  SPEED_160 = "speed_160"

  # Variable Message Signs (smart overhead gantries)
  VMS_SPEED_60 = "vms_speed_60"
  VMS_SPEED_80 = "vms_speed_80"
  VMS_SPEED_100 = "vms_speed_100"
  VMS_SPEED_120 = "vms_speed_120"
  VMS_FOG_80 = "vms_fog_80"

  # Regulatory & road-context signs
  SCHOOL_ZONE = "school_zone"
  SCHOOL_ZONE_30 = "school_zone_30"
  NO_OVERTAKING = "no_overtaking"
  NO_OVERTAKING_TRUCKS = "no_overtaking_trucks"
  ROUNDABOUT_AHEAD = "roundabout_ahead"
  GIVE_WAY = "give_way"
  STOP = "stop"
  NO_LANE_CHANGE = "no_lane_change"
  TOLL_GATE_SALIK = "toll_gate_salik"
  TOLL_GATE_DARB = "toll_gate_darb"
  TUNNEL_AHEAD = "tunnel_ahead"
  MIN_SPEED_60 = "min_speed_60"
  MIN_SPEED_80 = "min_speed_80"
  MIN_SPEED_100 = "min_speed_100"


# Ordered class list matching ONNX detector / classifier head indices
UAE_SIGN_CLASSES: tuple[UAESignClass, ...] = tuple(UAESignClass)
CLASS_ID_TO_SIGN: dict[int, UAESignClass] = dict(enumerate(UAE_SIGN_CLASSES))
SIGN_TO_CLASS_ID: dict[UAESignClass, int] = {c: i for i, c in enumerate(UAE_SIGN_CLASSES)}

SIGN_SPEED_MAP_KPH: dict[UAESignClass, float] = {
  UAESignClass.SPEED_30: 30.0,
  UAESignClass.SPEED_40: 40.0,
  UAESignClass.SPEED_50: 50.0,
  UAESignClass.SPEED_60: 60.0,
  UAESignClass.SPEED_70: 70.0,
  UAESignClass.SPEED_80: 80.0,
  UAESignClass.SPEED_90: 90.0,
  UAESignClass.SPEED_100: 100.0,
  UAESignClass.SPEED_110: 110.0,
  UAESignClass.SPEED_120: 120.0,
  UAESignClass.SPEED_130: 130.0,
  UAESignClass.SPEED_140: 140.0,
  UAESignClass.SPEED_160: 160.0,
  UAESignClass.VMS_SPEED_60: 60.0,
  UAESignClass.VMS_SPEED_80: 80.0,
  UAESignClass.VMS_SPEED_100: 100.0,
  UAESignClass.VMS_SPEED_120: 120.0,
  UAESignClass.VMS_FOG_80: 80.0,
  UAESignClass.SCHOOL_ZONE_30: 30.0,
}

VMS_CLASSES = frozenset({
  UAESignClass.VMS_SPEED_60,
  UAESignClass.VMS_SPEED_80,
  UAESignClass.VMS_SPEED_100,
  UAESignClass.VMS_SPEED_120,
  UAESignClass.VMS_FOG_80,
})


def normalize_arabic_digits(text: str) -> str:
  """Translate Eastern Arabic / Persian numerals to ASCII 0-9."""
  return text.translate(_ARABIC_DIGIT_MAP)


def parse_bilingual_speed_text(text: str) -> float | None:
  """
  Parse a speed value (km/h) from bilingual Arabic/English OCR text such as:
    '120 / ١٢٠', 'السرعة القصوى ٨٠', 'FOG 80 km/h', '٣٠ منطقة مدارس'.
  Returns None if no valid UAE posted speed is found.
  """
  if not text:
    return None
  norm = normalize_arabic_digits(text)
  nums = [int(m) for m in re.findall(r"\b(\d{2,3})\b", norm)]
  valid = [n for n in nums if n in VALID_UAE_SPEEDS_KPH]
  if not valid:
    return None
  # If both Arabic and English numerals were read, they normally match; take the lowest valid speed for safety.
  return float(min(valid))


@dataclass(frozen=True)
class SignDetection:
  """Single traffic sign detection from a vehicle/comma camera frame."""
  sign_class: UAESignClass
  confidence: float
  timestamp_s: float
  bbox_xyxy: tuple[float, float, float, float] = (0.0, 0.0, 64.0, 64.0)
  speed_kph: float | None = None
  is_vms: bool = False
  is_fog: bool = False
  source_camera: str = "roadCameraState"

  def resolved_speed_kph(self) -> float:
    if self.speed_kph is not None and math.isfinite(self.speed_kph) and self.speed_kph > 0.0:
      return float(self.speed_kph)
    return float(SIGN_SPEED_MAP_KPH.get(self.sign_class, 0.0))

  def bbox_height_px(self) -> float:
    return max(0.0, float(self.bbox_xyxy[3]) - float(self.bbox_xyxy[1]))


@dataclass(frozen=True)
class FusedSpeedLimit:
  """Output of CAN + camera + map speed-limit fusion."""
  limit_kph: float
  source: str  # "fused_min", "camera_vms_fog", "camera_vms", "camera", "can", "map", "none"
  confidence: float
  can_limit_kph: float
  camera_limit_kph: float
  map_limit_kph: float
  fog_active: bool = False
  vms_active: bool = False
  school_zone_detected: bool = False
  no_overtaking_detected: bool = False
  roundabout_ahead_detected: bool = False
  give_way_detected: bool = False
  stop_detected: bool = False


def letterbox_image(img_hwc: np.ndarray, target_size: int = 640) -> tuple[np.ndarray, float, tuple[int, int]]:
  """
  Resize uint8 HxWx3 RGB image with aspect-ratio preserving padding to target_size x target_size.
  Returns (CHW float32 array in [0, 1], scale, (pad_x, pad_y)).
  """
  if img_hwc.ndim != 3 or img_hwc.shape[2] != 3:
    raise ValueError(f"Expected HxWx3 RGB image, got shape {img_hwc.shape}")
  h, w = img_hwc.shape[:2]
  scale = min(target_size / max(h, 1), target_size / max(w, 1))
  new_w = max(1, int(round(w * scale)))
  new_h = max(1, int(round(h * scale)))

  # Pure-NumPy nearest/bilinear resize (avoids hard cv2/PIL dependency on stripped environments)
  y_idx = np.clip((np.arange(new_h) / scale).astype(np.int32), 0, h - 1)
  x_idx = np.clip((np.arange(new_w) / scale).astype(np.int32), 0, w - 1)
  resized = img_hwc[y_idx[:, None], x_idx[None, :]]

  canvas = np.full((target_size, target_size, 3), 114, dtype=np.uint8)
  pad_x = (target_size - new_w) // 2
  pad_y = (target_size - new_h) // 2
  canvas[pad_y:pad_y + new_h, pad_x:pad_x + new_w] = resized

  chw = np.transpose(canvas, (2, 0, 1)).astype(np.float32) / 255.0
  return chw, scale, (pad_x, pad_y)


def nms_boxes(boxes: np.ndarray, scores: np.ndarray, iou_threshold: float = 0.45) -> list[int]:
  """Pure-NumPy Non-Maximum Suppression for [N, 4] xyxy boxes."""
  if len(boxes) == 0:
    return []
  x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
  areas = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
  order = np.argsort(scores)[::-1]
  keep: list[int] = []
  while order.size > 0:
    i = int(order[0])
    keep.append(i)
    if order.size == 1:
      break
    rest = order[1:]
    xx1 = np.maximum(x1[i], x1[rest])
    yy1 = np.maximum(y1[i], y1[rest])
    xx2 = np.minimum(x2[i], x2[rest])
    yy2 = np.minimum(y2[i], y2[rest])
    inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
    union = areas[i] + areas[rest] - inter + 1e-6
    iou = inter / union
    order = rest[iou <= iou_threshold]
  return keep


class UAESignDetector:
  """
  Runtime ONNX wrapper for UAE traffic sign detection/classification.
  Loads an ONNX model via onnxruntime if installed and model_path exists; otherwise
  operates in pass-through/disabled mode so openpilot boots cleanly without weights.
  """

  def __init__(
    self,
    model_path: str | Path | None = None,
    input_size: int = 416,
    conf_threshold: float = 0.50,
    iou_threshold: float = 0.45,
    digit_model_path: str | Path | None = None,
    digit_conf_threshold: float = 0.55,
  ):
    self.model_path = Path(model_path) if model_path is not None else None
    self.input_size = int(input_size)
    self.conf_threshold = float(conf_threshold)
    self.iou_threshold = float(iou_threshold)
    self.digit_model_path = Path(digit_model_path) if digit_model_path is not None else None
    self.digit_conf_threshold = float(digit_conf_threshold)
    self._session = None
    self._input_name: str | None = None
    self._digit_session = None
    self._digit_input_name: str | None = None

    if self.model_path is not None and self.model_path.exists():
      self._load_session()
    if self.digit_model_path is not None and self.digit_model_path.exists():
      self._load_digit_session()

  @property
  def ready(self) -> bool:
    return self._session is not None

  def _load_session(self) -> None:
    try:
      import onnxruntime as ort  # type: ignore[import-not-found]
      providers = [p for p in ("QNNExecutionProvider", "CUDAExecutionProvider", "CPUExecutionProvider")
                   if p in ort.get_available_providers()]
      if not providers:
        providers = ["CPUExecutionProvider"]
      self._session = ort.InferenceSession(str(self.model_path), providers=providers)
      self._input_name = self._session.get_inputs()[0].name
    except Exception:
      self._session = None
      self._input_name = None

  def _load_digit_session(self) -> None:
    try:
      import onnxruntime as ort  # type: ignore[import-not-found]
      providers = [p for p in ("QNNExecutionProvider", "CUDAExecutionProvider", "CPUExecutionProvider")
                   if p in ort.get_available_providers()]
      if not providers:
        providers = ["CPUExecutionProvider"]
      self._digit_session = ort.InferenceSession(str(self.digit_model_path), providers=providers)
      self._digit_input_name = self._digit_session.get_inputs()[0].name
    except Exception:
      self._digit_session = None
      self._digit_input_name = None

  def detect(self, frame_rgb: np.ndarray, timestamp_s: float, source_camera: str = "roadCameraState") -> list[SignDetection]:
    """Run ONNX inference on an HxWx3 RGB frame. Returns empty list if model not loaded."""
    if self._session is None or self._input_name is None:
      return []
    chw, scale, (pad_x, pad_y) = letterbox_image(frame_rgb, self.input_size)
    inp = np.expand_dims(chw, axis=0)
    outputs = self._session.run(None, {self._input_name: inp})
    raw_out = outputs[0] if isinstance(outputs, (list, tuple)) else outputs
    if not isinstance(raw_out, np.ndarray):
      return []
    detections = self._decode_outputs([raw_out], timestamp_s, scale, pad_x, pad_y, source_camera)
    return self._refine_speed_digits(frame_rgb, detections)

  def _decode_outputs(
    self,
    outputs: Sequence[np.ndarray],
    timestamp_s: float,
    scale: float,
    pad_x: int,
    pad_y: int,
    source_camera: str,
  ) -> list[SignDetection]:
    """
    Decode either:
      * Classifier logits [1, num_classes] (for crop-based / smoke-test classifier), or
      * YOLO-style detector tensor [1, 4 + num_classes, N] / [1, N, 4 + num_classes].
    """
    if not outputs:
      return []
    out = np.asarray(outputs[0])
    if out.ndim == 2 and out.shape[0] == 1:
      # Classification head logits -> softmax
      logits = out[0] - np.max(out[0])
      probs = np.exp(logits) / np.sum(np.exp(logits))
      cls_id = int(np.argmax(probs))
      conf = float(probs[cls_id])
      if conf < self.conf_threshold or cls_id not in CLASS_ID_TO_SIGN:
        return []
      sign = CLASS_ID_TO_SIGN[cls_id]
      return [SignDetection(
        sign_class=sign,
        confidence=conf,
        timestamp_s=timestamp_s,
        is_vms=sign in VMS_CLASSES,
        is_fog=(sign == UAESignClass.VMS_FOG_80),
        source_camera=source_camera,
      )]

    if out.ndim != 3:
      return []
    preds = out[0]
    num_cls = len(UAE_SIGN_CLASSES)
    # Transpose [4+C, N] -> [N, 4+C] if needed
    if preds.shape[0] == 4 + num_cls and preds.shape[1] != 4 + num_cls:
      preds = preds.T
    if preds.shape[1] < 4 + num_cls:
      return []

    boxes_cxcywh = preds[:, :4]
    cls_scores = preds[:, 4:4 + num_cls]
    cls_ids = np.argmax(cls_scores, axis=1)
    confs = cls_scores[np.arange(len(cls_scores)), cls_ids]
    mask = confs >= self.conf_threshold
    if not np.any(mask):
      return []

    boxes_cxcywh = boxes_cxcywh[mask]
    cls_ids = cls_ids[mask]
    confs = confs[mask]

    cx, cy, bw, bh = boxes_cxcywh[:, 0], boxes_cxcywh[:, 1], boxes_cxcywh[:, 2], boxes_cxcywh[:, 3]
    x1 = (cx - bw / 2.0 - pad_x) / max(scale, 1e-6)
    y1 = (cy - bh / 2.0 - pad_y) / max(scale, 1e-6)
    x2 = (cx + bw / 2.0 - pad_x) / max(scale, 1e-6)
    y2 = (cy + bh / 2.0 - pad_y) / max(scale, 1e-6)
    xyxy = np.stack([x1, y1, x2, y2], axis=1)

    keep = nms_boxes(xyxy, confs, self.iou_threshold)
    results: list[SignDetection] = []
    for idx in keep:
      cid = int(cls_ids[idx])
      if cid not in CLASS_ID_TO_SIGN:
        continue
      sign = CLASS_ID_TO_SIGN[cid]
      b = xyxy[idx]
      results.append(SignDetection(
        sign_class=sign,
        confidence=float(confs[idx]),
        timestamp_s=timestamp_s,
        bbox_xyxy=(float(b[0]), float(b[1]), float(b[2]), float(b[3])),
        is_vms=sign in VMS_CLASSES,
        is_fog=(sign == UAESignClass.VMS_FOG_80),
        source_camera=source_camera,
      ))
    return results

  def _refine_speed_digits(self, frame_rgb: np.ndarray, detections: list[SignDetection]) -> list[SignDetection]:
    """Replace a static speed-limit class with the crop digit classifier when it is confident."""
    if self._digit_session is None or self._digit_input_name is None or not detections:
      return detections
    speeds = (30, 40, 50, 60, 70, 80, 90, 100, 110, 120, 130, 140, 160)
    speed_to_sign = {
      30: UAESignClass.SPEED_30, 40: UAESignClass.SPEED_40, 50: UAESignClass.SPEED_50,
      60: UAESignClass.SPEED_60, 70: UAESignClass.SPEED_70, 80: UAESignClass.SPEED_80,
      90: UAESignClass.SPEED_90, 100: UAESignClass.SPEED_100, 110: UAESignClass.SPEED_110,
      120: UAESignClass.SPEED_120, 130: UAESignClass.SPEED_130, 140: UAESignClass.SPEED_140,
      160: UAESignClass.SPEED_160,
    }
    h, w = frame_rgb.shape[:2]
    refined: list[SignDetection] = []
    for det in detections:
      if det.sign_class not in SIGN_SPEED_MAP_KPH or det.sign_class in VMS_CLASSES or det.is_vms:
        refined.append(det)
        continue
      x1, y1, x2, y2 = det.bbox_xyxy
      pad = 0.08 * max(x2 - x1, y2 - y1, 1.0)
      xa, ya = max(0, int(x1 - pad)), max(0, int(y1 - pad))
      xb, yb = min(w, int(x2 + pad)), min(h, int(y2 + pad))
      if xb - xa < 8 or yb - ya < 8:
        refined.append(det)
        continue
      crop = frame_rgb[ya:yb, xa:xb]
      ys = np.linspace(0, crop.shape[0] - 1, 64).astype(np.int32)
      xs = np.linspace(0, crop.shape[1] - 1, 64).astype(np.int32)
      resized = crop[ys][:, xs].astype(np.float32) / 255.0
      inp = np.transpose(resized, (2, 0, 1))[None, ...]
      logits = np.asarray(self._digit_session.run(None, {self._digit_input_name: inp})[0])[0]
      logits = logits - np.max(logits)
      probs = np.exp(logits) / np.sum(np.exp(logits))
      idx = int(np.argmax(probs))
      conf = float(probs[idx])
      if conf < self.digit_conf_threshold or idx >= len(speeds):
        refined.append(det)
        continue
      sign = speed_to_sign[speeds[idx]]
      refined.append(SignDetection(
        sign_class=sign,
        confidence=max(det.confidence, conf),
        timestamp_s=det.timestamp_s,
        bbox_xyxy=det.bbox_xyxy,
        speed_kph=float(speeds[idx]),
        is_vms=False,
        is_fog=False,
        source_camera=det.source_camera,
      ))
    return refined


@dataclass
class _ConfirmedSignState:
  limit_kph: float = 0.0
  confidence: float = 0.0
  confirmed_at_s: float = -1e9
  is_vms: bool = False
  is_fog: bool = False


class SpeedLimitFusion:
  """
  Fuses Tesla CAN speed limit (DAS_fusedSpeedLimit / DAS_visionOnlySpeedLimit, published as
  HelioraUAESpeedLimitKph), camera-detected UAE signs, and optional OpenStreetMap limits.

  Fusion policy:
    1. Tesla CAN is the primary speed limit whenever it is valid.
    2. The camera confirms CAN when a high-confidence speed sign agrees with it.
    3. The camera overrides CAN only after a high-confidence detection (>= 0.85), including
       fog/VMS 80 km/h gantries that Tesla does not expose as a separate class.
    4. Map fills in only when CAN is missing.
    5. Context signs Tesla does not expose (no overtaking, roundabout, school zone, give way, stop)
       are reported separately and do not change the speed limit by themselves.
  """

  def __init__(
    self,
    min_confidence: float = 0.55,
    high_confidence_single_frame: float = 0.85,
    override_confidence: float = 0.85,
    min_bbox_height_px: float = 16.0,
    confirm_frames: int = 2,
    confirm_window_s: float = 2.0,
    static_hold_s: float = 45.0,
    vms_hold_s: float = 120.0,
    can_release_s: float = 10.0,
    context_hold_s: float = 8.0,
  ):
    self.min_confidence = min_confidence
    self.high_confidence_single_frame = high_confidence_single_frame
    self.override_confidence = override_confidence
    self.min_bbox_height_px = min_bbox_height_px
    self.confirm_frames = confirm_frames
    self.confirm_window_s = confirm_window_s
    self.static_hold_s = static_hold_s
    self.vms_hold_s = vms_hold_s
    self.can_release_s = can_release_s
    self.context_hold_s = context_hold_s

    self._pending_speed_obs: list[tuple[float, float, float, bool, bool]] = []  # (t, speed, conf, is_vms, is_fog)
    self._cam_state = _ConfirmedSignState()
    self._last_can_limit_kph: float = 0.0
    self._context_timestamps: dict[str, float] = {}

  def reset(self) -> None:
    self._pending_speed_obs.clear()
    self._cam_state = _ConfirmedSignState()
    self._last_can_limit_kph = 0.0
    self._context_timestamps.clear()

  def _ingest_detections(self, detections: Iterable[SignDetection], t: float) -> None:
    # Prune old pending observations outside confirm_window_s
    self._pending_speed_obs = [
      obs for obs in self._pending_speed_obs if (t - obs[0]) <= self.confirm_window_s
    ]

    for det in detections:
      if not math.isfinite(det.confidence) or det.confidence < self.min_confidence:
        continue
      if det.bbox_height_px() > 0.0 and det.bbox_height_px() < self.min_bbox_height_px:
        continue

      # Track non-speed contextual signs
      if det.sign_class in (UAESignClass.SCHOOL_ZONE, UAESignClass.SCHOOL_ZONE_30):
        self._context_timestamps["school_zone"] = t
      elif det.sign_class in (UAESignClass.NO_OVERTAKING, UAESignClass.NO_OVERTAKING_TRUCKS):
        self._context_timestamps["no_overtaking"] = t
      elif det.sign_class == UAESignClass.ROUNDABOUT_AHEAD:
        self._context_timestamps["roundabout_ahead"] = t
      elif det.sign_class == UAESignClass.GIVE_WAY:
        self._context_timestamps["give_way"] = t
      elif det.sign_class == UAESignClass.STOP:
        self._context_timestamps["stop"] = t

      speed = det.resolved_speed_kph()
      if speed <= 0.0:
        continue

      is_vms = det.is_vms or (det.sign_class in VMS_CLASSES)
      is_fog = det.is_fog or (det.sign_class == UAESignClass.VMS_FOG_80)
      self._pending_speed_obs.append((t, speed, det.confidence, is_vms, is_fog))

      # Check confirmation
      matching = [obs for obs in self._pending_speed_obs if abs(obs[1] - speed) < 1e-3]
      confirmed = (
        det.confidence >= self.high_confidence_single_frame
        or len(matching) >= self.confirm_frames
      )
      if confirmed:
        best_conf = max(obs[2] for obs in matching)
        any_vms = any(obs[3] for obs in matching)
        any_fog = any(obs[4] for obs in matching)
        self._cam_state = _ConfirmedSignState(
          limit_kph=speed,
          confidence=best_conf,
          confirmed_at_s=t,
          is_vms=any_vms,
          is_fog=any_fog,
        )

  def update(
    self,
    t: float,
    can_limit_kph: float = 0.0,
    detections: Iterable[SignDetection] = (),
    map_limit_kph: float = 0.0,
  ) -> FusedSpeedLimit:
    """Update fusion state at timestamp t (seconds) and return FusedSpeedLimit."""
    self._ingest_detections(detections, t)

    can_lim = float(can_limit_kph) if (math.isfinite(can_limit_kph) and can_limit_kph > 0.0) else 0.0
    map_lim = float(map_limit_kph) if (math.isfinite(map_limit_kph) and map_limit_kph > 0.0) else 0.0

    # Expire stale camera sign
    cam_lim = 0.0
    cam_conf = 0.0
    vms_active = False
    fog_active = False
    if self._cam_state.limit_kph > 0.0:
      age = t - self._cam_state.confirmed_at_s
      hold = self.vms_hold_s if (self._cam_state.is_vms or self._cam_state.is_fog) else self.static_hold_s
      # Release stale static camera sign if CAN jumped up significantly after can_release_s
      can_released = (
        not self._cam_state.is_vms
        and not self._cam_state.is_fog
        and age >= self.can_release_s
        and can_lim >= self._cam_state.limit_kph + 20.0
        and self._last_can_limit_kph > 0.0
        and can_lim > self._last_can_limit_kph
      )
      if age <= hold and not can_released:
        cam_lim = self._cam_state.limit_kph
        cam_conf = self._cam_state.confidence
        vms_active = self._cam_state.is_vms
        fog_active = self._cam_state.is_fog
      else:
        self._cam_state = _ConfirmedSignState()

    if can_lim > 0.0:
      self._last_can_limit_kph = can_lim

    # CAN is primary. Camera may confirm it, or override it only at high confidence.
    if can_lim > 0.0:
      # Override only downward: a high-confidence camera limit below CAN is the safer posted value.
      if cam_lim > 0.0 and cam_conf >= self.override_confidence and cam_lim + 1.0 < can_lim:
        final_lim = cam_lim
        final_src = "camera_vms_fog" if fog_active else ("camera_vms" if vms_active else "camera_override")
        final_conf = cam_conf
      elif cam_lim > 0.0 and abs(cam_lim - can_lim) < 1.0:
        final_lim, final_src, final_conf = can_lim, "can_confirmed", max(cam_conf, 0.90)
      else:
        final_lim, final_src, final_conf = can_lim, "can", 0.90
    elif cam_lim > 0.0:
      final_lim = cam_lim
      final_src = "camera_vms_fog" if fog_active else ("camera_vms" if vms_active else "camera")
      final_conf = cam_conf
    elif map_lim > 0.0:
      final_lim, final_src, final_conf = map_lim, "map", 0.75
    else:
      final_lim, final_src, final_conf = 0.0, "none", 0.0

    school_det = (t - self._context_timestamps.get("school_zone", -1e9)) <= self.context_hold_s
    no_overtake_det = (t - self._context_timestamps.get("no_overtaking", -1e9)) <= self.context_hold_s
    rb_det = (t - self._context_timestamps.get("roundabout_ahead", -1e9)) <= self.context_hold_s
    give_way_det = (t - self._context_timestamps.get("give_way", -1e9)) <= self.context_hold_s
    stop_det = (t - self._context_timestamps.get("stop", -1e9)) <= self.context_hold_s

    return FusedSpeedLimit(
      limit_kph=final_lim,
      source=final_src,
      confidence=final_conf,
      can_limit_kph=can_lim,
      camera_limit_kph=cam_lim,
      map_limit_kph=map_lim,
      fog_active=fog_active,
      vms_active=vms_active,
      school_zone_detected=school_det,
      no_overtaking_detected=no_overtake_det,
      roundabout_ahead_detected=rb_det,
      give_way_detected=give_way_det,
      stop_detected=stop_det,
    )
