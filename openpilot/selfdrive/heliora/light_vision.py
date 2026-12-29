"""Finds traffic lights in the road camera, and decides if a red one is ahead of this car.

The network is lightd-v4 by Sculptor AI (CC BY-NC-SA 4.0, see models/LICENSE.lightd-v4), used as published. It was made for the
comma four's road camera and has been checked by its makers in daylight only. It finds lights, reads their colour and arrows,
but doesn't know which lane they are for, how far they are, or whether they stand still. RedLightTracker works that out.
"""
from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from openpilot.selfdrive.heliora.speed_bump_vision import REFERENCE_FOCAL_PX, TinygradSession, sample_nv12

MODEL_PATH = Path(__file__).resolve().parent / "models" / "lightd_v4.onnx"
COMPILED_PATH = Path(__file__).resolve().parents[1] / "modeld" / "models" / "lightd_v4_tinygrad.safetensors"
VIEW_W, VIEW_H = 1344, 384  # the band above the horizon
STRIDE = 4
RED, YELLOW, GREEN, OFF, UNSURE = range(5)

SCORE = 0.54  # the makers' operating point
SCORE_KNOWN = 0.40  # to keep following a light that was already found
COLOR_SURE = 0.7  # an unlit light is often read as a weak red
GATE_PX = 24.0
SIGMA_PX = 8.0  # how far the car's pitch moves a light in the picture
HEIGHTS = np.arange(1.5, 8.01, 0.25)  # of a light above the camera, m
HEIGHT, HEIGHT_SIGMA = 4.5, 0.8
MOVES_CHI2 = 4.0
MOVES_AFTER_M = 5.0
MAX_M = 100.0
MAX_SIDE_M = 15.0
MAX_START_SPEED = 100 / 3.6
RED_VOTES, VOTES = 4, 5
LOST_S = 1.0
STOP_BEFORE_LIGHT_M = 20.0  # most lights hang over the far side of the junction
MAX_BRAKE = 3.4
COMMITTED_BRAKE = 3.0


@dataclass(frozen=True)
class Light:
  """A light in pixels of the comma four's road camera, right of and above the point the car drives to."""
  x: float
  y: float
  color: int
  arrow: bool  # for a turn
  score: float


class LightNet:
  """Compiled with tinygrad on the comma, which has no onnxruntime. The ONNX file is for a PC."""

  def __init__(self) -> None:
    self.available = False
    self.fallback_reason = ""
    try:
      if COMPILED_PATH.exists():
        self._session = TinygradSession(MODEL_PATH.stem)
      else:
        import importlib
        ort = importlib.import_module("onnxruntime")
        self._session = ort.InferenceSession(str(MODEL_PATH), providers=["CPUExecutionProvider"])
      self.available = True
    except Exception as exc:
      self.fallback_reason = f"light detector failed to load: {exc}"

  def infer(self, buf, center_x: float, horizon: tuple[float, float], focal: float) -> list[Light]:
    step = focal / REFERENCE_FOCAL_PX
    left, top = center_x - step * VIEW_W / 2, round(horizon[1]) - step * VIEW_H
    bgr, inside = sample_nv12(buf, left, top, step, VIEW_W, VIEW_H)
    bgr[~inside] = 0.0
    rgb = np.clip(bgr[..., ::-1], 0, 255).astype(np.uint8).astype(np.float32)
    out = self._session.run(None, {"img": rgb.transpose(2, 0, 1)[None]})[0][0]
    return decode(out, (horizon[0] - left) / step)


def decode(out: np.ndarray, horizon_x: float) -> list[Light]:
  lights = []
  for row, col in zip(*np.nonzero(out[0] * out[1] >= SCORE_KNOWN), strict=True):
    cell = out[:, row, col]
    color = int(np.argmax(cell[6:10]))
    lights.append(Light(x=float((col + cell[4]) * STRIDE - horizon_x), y=float(VIEW_H - (row + cell[5]) * STRIDE),
                        color=color if cell[6 + color] >= COLOR_SURE else UNSURE, arrow=bool(cell[11] + cell[12] > 0.5), score=float(cell[0])))
  return lights


@dataclass
class Track:
  """One light over time. `driven` is how far the car had come, so the light's own place on that scale stays the same."""
  x: float
  y: float
  color: int
  driven: deque = field(default_factory=lambda: deque(maxlen=40))
  ys: deque = field(default_factory=lambda: deque(maxlen=40))
  colors: deque = field(default_factory=lambda: deque(maxlen=VOTES))
  arrows: deque = field(default_factory=lambda: deque(maxlen=15))
  unseen_s: float = 0.0
  could_go: bool = False  # it was green or yellow before
  passing: bool = False
  place: float = 0.0
  height: float = HEIGHT
  moves: bool = False

  def see(self, light: Light, driven: float) -> None:
    self.x, self.y, self.color, self.unseen_s = light.x, light.y, light.color, 0.0
    self.driven.append(driven)
    self.ys.append(max(light.y, 1.0))
    self.colors.append(light.color)
    self.arrows.append(light.arrow)
    self.could_go |= light.color in (GREEN, YELLOW)
    self._locate()

  def _locate(self) -> None:
    """A light that stands still rises in the picture as the car comes closer, and how fast gives its height and distance."""
    s, y = np.array(self.driven), np.array(self.ys)
    places = s + REFERENCE_FOCAL_PX * HEIGHTS[:, None] / y
    weights = (y ** 2 / (SIGMA_PX * REFERENCE_FOCAL_PX * HEIGHTS[:, None])) ** 2
    mean = np.sum(places * weights, axis=1) / np.sum(weights, axis=1)
    misfit = np.sum(weights * (places - mean[:, None]) ** 2, axis=1)
    best = int(np.argmin(misfit + ((HEIGHTS - HEIGHT) / HEIGHT_SIGMA) ** 2))
    self.place, self.height = float(mean[best]), float(HEIGHTS[best])
    self.moves = s[-1] - s[0] > MOVES_AFTER_M and misfit[best] / len(s) > MOVES_CHI2

  def expected(self, driven: float) -> tuple[float, float]:
    y = REFERENCE_FOCAL_PX * self.height / max(self.place - driven, 1.0)
    return self.x * y / max(self.y, 1.0), y

  def side_m(self) -> float:
    return self.x * self.height / max(self.y, 1.0)

  def votes(self, color: int) -> int:
    return sum(c == color for c in self.colors)

  @property
  def for_us(self) -> bool:
    return not self.moves and sum(self.arrows) * 2 <= len(self.arrows) and abs(self.side_m()) < MAX_SIDE_M


class RedLightTracker:
  """Says how far the car may still drive when a red light is ahead, or None."""

  def __init__(self) -> None:
    self.tracks: list[Track] = []
    self.driven = 0.0
    self.target: Track | None = None

  def update(self, dt: float, v_ego: float, lights: list[Light], gas_pressed: bool = False) -> float | None:
    self.driven += max(0.0, v_ego) * dt
    self._match(dt, lights)
    if gas_pressed:
      # The driver knows better, also about the lights beside this one
      for track in self.tracks:
        track.passing = True
      self.target = None
      return None
    if self.target is not None and not self._still_red(self.target):
      self.target = None
    reds = [t for t in self.tracks if t.unseen_s == 0.0 and self._is_red(t, v_ego)]
    if reds:
      self.target = min(reds, key=lambda t: t.place)
    return None if self.target is None else max(0.5, self.target.place - self.driven - STOP_BEFORE_LIGHT_M)

  def _match(self, dt: float, lights: list[Light]) -> None:
    free = list(lights)
    for track in sorted(self.tracks, key=lambda t: -len(t.ys)):
      x, y = track.expected(self.driven)
      near = [li for li in free if max(abs(li.x - x), abs(li.y - y)) < GATE_PX]
      if near:
        light = min(near, key=lambda li: math.hypot(li.x - x, li.y - y))
        free.remove(light)
        track.see(light, self.driven)
      else:
        track.unseen_s += dt
        track.colors.append(None)
    self.tracks = [t for t in self.tracks if t is self.target or t.unseen_s <= LOST_S]
    for light in free:
      if light.score >= SCORE:
        self.tracks.append(Track(light.x, light.y, light.color))
        self.tracks[-1].see(light, self.driven)

  def _is_red(self, track: Track, v_ego: float) -> bool:
    if track is self.target:
      return track.color == RED
    distance = track.place - self.driven
    if track.passing or track.color != RED or track.votes(RED) < RED_VOTES or not track.for_us or not 0.0 < distance < MAX_M:
      return False
    if self._green_beside(track) or v_ego > MAX_START_SPEED:
      return False
    # It just turned red and the car can't stop at the line any more, or it can't even stop before the light
    committed = track.could_go and v_ego ** 2 > 2 * COMMITTED_BRAKE * max(distance - STOP_BEFORE_LIGHT_M, 0.0)
    track.passing = v_ego > 2.0 and (committed or v_ego ** 2 > 2 * MAX_BRAKE * distance)
    return not track.passing

  def _still_red(self, track: Track) -> bool:
    if self.driven > track.place or track.moves or self._green_beside(track):
      return False
    if track.unseen_s == 0.0:
      return track.color in (RED, OFF, UNSURE)
    # Close to the light it leaves the picture at the top, and the red still counts
    return track.expected(self.driven)[1] > VIEW_H - GATE_PX or track.unseen_s <= LOST_S

  def _green_beside(self, red: Track) -> bool:
    """Green for driving on at the same junction or a nearer one, so the red is for another lane, or not reached yet."""
    reach = 1.3 * (red.place - self.driven) + 10.0
    return any(t.for_us and t.unseen_s <= 0.5 and t.color == GREEN and t.votes(GREEN) >= 2 and 0.0 < t.place - self.driven < reach
               for t in self.tracks)
