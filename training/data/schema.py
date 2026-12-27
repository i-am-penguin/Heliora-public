"""Common Heliora frame + trajectory sample used by every data-source adapter."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from PIL import Image

from training.data.comma2k19 import (
  DESIRE_LEN,
  IDX_N,
  MODEL_H,
  MODEL_W,
  PLAN_WIDTH,
  T_IDXS,
  yuv420p_to_openpilot_6ch,
)


MIDDLE_EAST_NAMES = (
  "united arab emirates", "uae", "dubai", "abu dhabi", "saudi", "qatar",
  "kuwait", "oman", "bahrain", "jordan", "egypt", "cairo", "lebanon", "iraq",
)


@dataclass
class UnifiedSample:
  source: str
  segment_id: str
  frame_idx: int
  new_img: np.ndarray
  desire: np.ndarray
  traffic_convention: np.ndarray
  action_t: np.ndarray
  target_plan: np.ndarray
  target_action: np.ndarray
  v_ego: float
  license: str
  deploy_ok: bool
  region: str = "unknown"
  right_hand_traffic: bool = True
  highway: bool = False
  safety_weight: float = 1.0
  has_camera: bool = True
  has_trajectory: bool = True
  extras: dict = field(default_factory=dict)


def rgb_to_openpilot_img(rgb: np.ndarray) -> np.ndarray:
  """Resize an HxWx3 RGB frame to Scarab's dual-cam 6-ch YUV420 tensor."""
  im = Image.fromarray(rgb.astype(np.uint8), mode="RGB").resize((MODEL_W, MODEL_H), Image.BILINEAR)
  yuv = np.asarray(im.convert("YCbCr"), dtype=np.uint8)
  y = yuv[:, :, 0]
  u = yuv[::2, ::2, 1]
  v = yuv[::2, ::2, 2]
  ch = yuv420p_to_openpilot_6ch(y, u, v)
  return np.stack([ch, ch], axis=0)


def blank_img() -> np.ndarray:
  return np.zeros((2, 6, 128, 256), dtype=np.uint8)


def default_desire() -> np.ndarray:
  return np.zeros((DESIRE_LEN,), dtype=np.float32)


def traffic_convention(right_hand: bool = True) -> np.ndarray:
  return np.array([[1.0, 0.0] if right_hand else [0.0, 1.0]], dtype=np.float32)


def default_action_t() -> np.ndarray:
  return np.array([[0.2, 0.2]], dtype=np.float32)


def plan_from_speed_curve(v: float, yaw_rate: float = 0.0, long_acc: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
  t = T_IDXS
  x = v * t + 0.5 * long_acc * (t ** 2)
  y = 0.5 * yaw_rate * v * (t ** 2)
  z = np.zeros_like(t)
  vx = v + long_acc * t
  vy = yaw_rate * v * t
  vz = np.zeros_like(t)
  ax = np.full_like(t, long_acc)
  ay = np.full_like(t, yaw_rate * v)
  az = np.zeros_like(t)
  yaw = yaw_rate * t
  euler = np.stack([np.zeros_like(t), np.zeros_like(t), yaw], axis=-1)
  orate = np.stack([np.zeros_like(t), np.zeros_like(t), np.full_like(t, yaw_rate)], axis=-1)
  plan = np.concatenate([
    np.stack([x, y, z], axis=-1),
    np.stack([vx, vy, vz], axis=-1),
    np.stack([ax, ay, az], axis=-1),
    euler,
    orate,
  ], axis=-1).astype(np.float32)
  action = np.array([float(np.clip(v * yaw_rate, -5, 5)), float(np.clip(long_acc, -6, 4))], dtype=np.float32)
  return plan, action


def plan_from_xy_traj(xy: np.ndarray, times: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
  """Resample an ego-frame XY trajectory onto openpilot T_IDXS."""
  xy = np.asarray(xy, dtype=np.float32)
  times = np.asarray(times, dtype=np.float32)
  if len(times) < 2:
    return plan_from_speed_curve(0.0)
  x = np.interp(T_IDXS, times, xy[:, 0])
  y = np.interp(T_IDXS, times, xy[:, 1])
  z = np.zeros_like(x)
  vx = np.gradient(x, T_IDXS, edge_order=1)
  vy = np.gradient(y, T_IDXS, edge_order=1)
  vz = np.zeros_like(x)
  ax = np.clip(np.gradient(vx, T_IDXS, edge_order=1), -10, 10)
  ay = np.clip(np.gradient(vy, T_IDXS, edge_order=1), -10, 10)
  az = np.zeros_like(x)
  yaw = np.arctan2(vy, np.maximum(vx, 1e-3))
  euler = np.stack([np.zeros_like(yaw), np.zeros_like(yaw), yaw], axis=-1)
  orate = np.clip(np.gradient(euler, T_IDXS, axis=0, edge_order=1), -2, 2)
  plan = np.concatenate([
    np.stack([x, y, z], axis=-1),
    np.stack([vx, vy, vz], axis=-1),
    np.stack([ax, ay, az], axis=-1),
    euler,
    orate,
  ], axis=-1).astype(np.float32)
  v = float(np.hypot(vx[0], vy[0]))
  yaw_rate = float(orate[0, 2])
  action = np.array([float(np.clip(v * yaw_rate, -5, 5)), float(np.clip(ax[0], -6, 4))], dtype=np.float32)
  return plan, action


def safety_weight(action: np.ndarray, v_ego: float, highway: bool, region: str) -> float:
  lat, lon = float(action[0]), float(action[1])
  w = 1.0
  if lon < -1.5:
    w *= 2.5  # hard brake
  if abs(lat) > 1.5:
    w *= 2.0  # strong lateral
  if v_ego > 22.0:
    w *= 1.3  # highway speed
  if highway:
    w *= 1.2
  if is_middle_east(region):
    w *= 1.8
  return float(w)


def is_middle_east(text: str) -> bool:
  import re
  t = (text or "").lower()
  return any(re.search(rf"\b{re.escape(name)}\b", t) for name in MIDDLE_EAST_NAMES)


def load_rgb(path: Path) -> np.ndarray:
  return np.asarray(Image.open(path).convert("RGB"))
