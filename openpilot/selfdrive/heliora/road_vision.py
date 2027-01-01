"""Finds how far the free road goes to the left and right, up to a kerb, a sand or grass edge, or a parked car.

The driving model's own road edges are trained for marked roads. On recorded unmarked streets they miss a parked car by
1.4 m and a kerb by 0.4 m (median). This uses PIDNet-S (MIT licence, trained on Cityscapes) instead, which labels every pixel.
"""
import importlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from openpilot.common.hardware import PC

MODEL_PATH = Path(__file__).resolve().parent / "models" / "heliora_road.onnx"
LOOKS_PER_SECOND = 2.0

# The model sees the road like a camera with this focal length, with the horizon on this row
WIDTH, HEIGHT = 384, 128  # 1.15 billion multiplications
FOCAL = 360.0
HORIZON_ROW = 16.0
STRIDE = 8  # pixels per output cell

ROAD = 0
OBJECTS = (11, 12, 13, 14, 15, 16, 17, 18)  # people, cars, trucks, bikes. Their wheels are further away than their sides.
OBJECT_INSET = 0.5  # m

DISTANCES = np.array([6.0, 7.0, 8.0, 9.0, 10.0, 12.0, 14.0, 16.0, 18.0, 20.0, 22.0, 24.0, 26.0, 28.0, 30.0, 33.0, 36.0])
MIN_GAP = 0.25      # m, thinner things on the road are cracks and noise


@dataclass(frozen=True)
class RoadEdges:
  """Free road in the car's frame at DISTANCES. Right is positive. NaN where no edge is in view."""
  left: np.ndarray
  right: np.ndarray
  clear_to: float = 0.0  # m, the driven path is free road up to here, seen up to DISTANCES[-1]
  blocked_by_object: bool = False  # a car, bike or person stands there, rather than a kerb, sand or a shadow


class RoadNet:
  """Runs the model on the comma's CPU through vision_runtime.py, which keeps it out of the way of the driving model."""
  def __init__(self, model_path: Path = MODEL_PATH, threads: int = 1) -> None:
    self.session: Any = None
    self.runtime: Any = None
    self.fallback_reason = "no road model"
    if not model_path.exists():
      return
    try:
      try:
        runtime = importlib.import_module("openpilot.selfdrive.heliora.vision_runtime")
      except ImportError:
        runtime = None
      if runtime is not None:
        self.session = self.runtime = runtime.load(model_path, LOOKS_PER_SECOND)
      elif PC:
        ort = importlib.import_module("onnxruntime")
        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        self.session = ort.InferenceSession(str(model_path), sess_options=options, providers=["CPUExecutionProvider"])
      else:
        self.fallback_reason = "nothing to run the road model with"
    except Exception as exc:
      self.fallback_reason = f"road model failed to load: {exc}"

  def due(self) -> bool:
    """Whether the driving software leaves time for a look now."""
    return self.runtime is None or self.runtime.due()

  @property
  def available(self) -> bool:
    return self.session is not None

  def infer(self, bgr: np.ndarray) -> np.ndarray:
    """Class scores, classes x HEIGHT/8 x WIDTH/8."""
    assert self.session is not None
    image = bgr[None, :, :, ::-1].transpose(0, 3, 1, 2).astype(np.float32) / 255.0
    return np.asarray(self.session.run(None, {"image": image})[0], dtype=np.float32)[0]


def _edge(road: np.ndarray, start: int, step: int, gap: int) -> int | None:
  """Column of the last road pixel before the first gap, going from start in the direction of step."""
  row = road[start::step] if step > 0 else road[start::-1]
  if not row[0]:
    return None
  off = np.concatenate(([0], np.cumsum(~row)))
  gaps = np.flatnonzero(off[gap:] - off[:-gap] == gap)
  return start + step * (int(gaps[0]) - 1) if len(gaps) else None


def find_edges(scores: np.ndarray, path_y: np.ndarray, camera_height: float) -> RoadEdges:
  """path_y is the y of the driven path at DISTANCES, where the search starts."""
  margin = scores[ROAD] - np.max(np.delete(scores, ROAD, axis=0), axis=0)
  is_object = np.isin(np.argmax(scores, axis=0), OBJECTS)
  columns = (np.arange(WIDTH) + 0.5) / STRIDE - 0.5
  left, right = np.full(len(DISTANCES), np.nan), np.full(len(DISTANCES), np.nan)
  clear_to, blocked, blocked_by_object = 0.0, False, False
  for i, distance in enumerate(DISTANCES):
    scale = FOCAL / distance
    row = (HORIZON_ROW + scale * camera_height + 0.5) / STRIDE - 0.5
    start = int(round(WIDTH / 2 + path_y[i] * scale))
    if not 0.0 <= row <= margin.shape[0] - 1 or not 0 <= start < WIDTH:
      continue
    above = min(int(row), margin.shape[0] - 2)
    line = margin[above] + (row - above) * (margin[above + 1] - margin[above])
    road = np.interp(columns, np.arange(len(line)), line) > 0.0
    gap = int(MIN_GAP * scale) + 1
    if not blocked and not road[start]:
      cell = int(np.clip(start / STRIDE, 0, is_object.shape[1] - 1))
      blocked, blocked_by_object = True, bool(is_object[max(0, above - 1):above + 2, max(0, cell - 1):cell + 2].any())
    clear_to = clear_to if blocked else float(distance)
    for side, edges in ((-1, left), (1, right)):
      column = _edge(road, start, side, gap)
      if column is None:
        continue
      cell = int(np.clip((column + side * 0.5 * gap) / STRIDE, 0, is_object.shape[1] - 1))
      near_object = is_object[max(0, above - 1):above + 2, max(0, cell - 1):cell + 2].any()
      edges[i] = (column - WIDTH / 2) / scale - side * (OBJECT_INSET if near_object else 0.0)
  return RoadEdges(left, right, clear_to, blocked_by_object)
