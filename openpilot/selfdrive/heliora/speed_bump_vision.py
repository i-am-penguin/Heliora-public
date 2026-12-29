"""Finds speed bumps in the road camera, painted or not.

The model is a one-class YOLOX-Nano. It looks at a 416x416 crop around the horizon at the
camera's own resolution, because a bump 40 m away is only a few pixels tall and would vanish
in a shrunken full frame. No trained model ships yet: see tools/heliora_bump_det/README.md.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from openpilot.selfdrive.controls.lib.heliora_detector.yolox import INPUT_SIZE, Detection, YoloxNano

MODEL_PATH = Path(__file__).resolve().parent / "models" / "heliora_speed_bumps.onnx"
COMPILED_PATH = Path(__file__).resolve().parents[1] / "modeld" / "models" / "heliora_speed_bumps_tinygrad.safetensors"
SCORE = 0.5
REFERENCE_FOCAL_PX = 1141.5  # comma four road camera
ROWS_ABOVE_HORIZON = 100
MIN_RANGE_M = 3.0
MAX_RANGE_M = 60.0
MIN_WIDTH_M = 1.8
MAX_BUMPS = 4


@dataclass(frozen=True)
class SeenBump:
  """A bump in the car's frame. Distance is from the camera, and right is positive."""
  distance: float
  y_left: float
  y_right: float
  prob: float


class TinygradSession:
  """A compiled model, with the one onnxruntime call that is used here. This is what runs on the comma."""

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


class BumpNet(YoloxNano):
  """YOLOX decoding with a one-class model, compiled with tinygrad like the driving model, or an ONNX file on a PC."""

  def __init__(self, model_path: str | Path = MODEL_PATH, score_thr: float = SCORE):
    super().__init__(model_path, score_thr)

  def _load(self) -> None:
    try:
      if self.model_path == MODEL_PATH and COMPILED_PATH.exists():
        self.session = TinygradSession(MODEL_PATH.stem)
      elif self.model_path.exists():
        import importlib
        ort = importlib.import_module("onnxruntime")
        self.session = ort.InferenceSession(str(self.model_path), providers=["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name
      else:
        # Do not fall back to the parent's COCO model, which knows no bumps.
        self.fallback_reason = "no trained speed bump model"
        return
      self.available = True
    except Exception as exc:
      self.fallback_reason = f"speed bump model failed to load: {exc}"

  def decode(self, raw: np.ndarray, scale: float, pad_x: int, pad_y: int, image_w: int, image_h: int) -> list[Detection]:
    # Exported as 1 x 6 x boxes, see train_bumps.py
    return super().decode(np.asarray(raw).transpose(0, 2, 1), scale, pad_x, pad_y, image_w, image_h)


def sample_nv12(buf, left: float, top: float, step: float, width: int, height: int) -> tuple[np.ndarray, np.ndarray]:
  """Cut a window out of an NV12 frame, taking one pixel per `step`. Returns it as BGR, and which pixels lie inside the frame."""
  cols = np.round(left + step * np.arange(width)).astype(int)
  rows = np.round(top + step * np.arange(height)).astype(int)
  inside = ((rows >= 0) & (rows < buf.height))[:, None] & ((cols >= 0) & (cols < buf.width))[None, :]
  cols, rows = np.clip(cols, 0, buf.width - 1), np.clip(rows, 0, buf.height - 1)

  data = np.frombuffer(buf.data, dtype=np.uint8)
  y = data[rows[:, None] * buf.stride + cols[None, :]].astype(np.float32)
  uv = buf.uv_offset + (rows[:, None] // 2) * buf.stride + (cols[None, :] // 2) * 2
  u, v = data[uv].astype(np.float32) - 128.0, data[uv + 1].astype(np.float32) - 128.0
  return np.stack([y + 1.772 * u, y - 0.344 * u - 0.714 * v, y + 1.402 * v], axis=-1), inside


def crop_road(buf, horizon: tuple[float, float], focal: float) -> tuple[np.ndarray, tuple[float, float], float]:
  """Cut the model input out of an NV12 frame.

  Returns the BGR crop, the frame pixel of its top left corner and the frame pixels per crop pixel.
  """
  step = focal / REFERENCE_FOCAL_PX
  left = horizon[0] - step * INPUT_SIZE / 2
  top = horizon[1] - step * ROWS_ABOVE_HORIZON
  bgr, inside = sample_nv12(buf, left, top, step, INPUT_SIZE, INPUT_SIZE)
  bgr[~inside] = 114.0
  return np.clip(bgr, 0, 255).astype(np.uint8), (left, top), step


def locate(detections: list[Detection], corner: tuple[float, float], step: float, horizon: tuple[float, float],
           focal: float, camera_height: float) -> list[SeenBump]:
  """Turn boxes into road positions, nearest first, assuming the road is flat up to the bump."""
  bumps = []
  for det in detections:
    x1, _, x2, y2 = det.box
    below_horizon = corner[1] + step * y2 - horizon[1]
    if below_horizon <= 0.0:
      continue
    distance = focal * camera_height / below_horizon
    y_left, y_right = ((corner[0] + step * x - horizon[0]) * distance / focal for x in (x1, x2))
    if MIN_RANGE_M <= distance <= MAX_RANGE_M and y_right - y_left >= MIN_WIDTH_M:
      bumps.append(SeenBump(distance, y_left, y_right, det.prob))
  return sorted(bumps, key=lambda b: b.distance)[:MAX_BUMPS]
