"""Camera rig definitions (comma four + Tesla HW4 side/rear cameras) and UAE visual augmentation.

Supports:
  - Comma four dual cameras: rgb_road (40 deg FOV) + rgb_wide (120 deg FOV), with configurable
    CameraMount pitch/yaw/roll/lateral_offset applied directly to sensor extrinsics.
  - Optional Tesla HW4 multi-camera rig (--multicam) for feature/multicam:
      * tesla_left_repeater  (rear-left fender, 90 deg FOV)
      * tesla_right_repeater (rear-right fender, 90 deg FOV)
      * tesla_left_pillar    (forward-left B-pillar, 90 deg FOV)
      * tesla_right_pillar   (forward-right B-pillar, 90 deg FOV)
      * tesla_rear           (rearview, 130 deg FOV)
  - Real-time UAE visual condition filter (sand haze, sandstorm, night, low-sun glare, desert fog,
    and worn/sand-dusted lane markings) applied to rendered RGB frames before VisionIPC publish.
"""
from __future__ import annotations

import json
import socket
import time
from dataclasses import dataclass
from typing import Any

import numpy as np

from tools.heliora_sim.generator import EnvironmentConfig, MountConfig

COMMA_W = 1928
COMMA_H = 1208
TESLA_SIDE_W = 1280
TESLA_SIDE_H = 960


@dataclass(frozen=True)
class CameraSensorSpec:
  name: str
  fov_deg: float
  width: int
  height: int
  pos_xyz: tuple[float, float, float]   # vehicle frame: x=right, y=forward, z=up (MetaDrive/Panda3D)
  hpr_deg: tuple[float, float, float]   # heading (yaw), pitch, roll in degrees


TESLA_HW4_CAMERA_RIG: tuple[CameraSensorSpec, ...] = (
  CameraSensorSpec("tesla_left_repeater", 90.0, TESLA_SIDE_W, TESLA_SIDE_H, (-0.92, 0.90, 0.85), (155.0, -2.0, 0.0)),
  CameraSensorSpec("tesla_right_repeater", 90.0, TESLA_SIDE_W, TESLA_SIDE_H, (0.92, 0.90, 0.85), (-155.0, -2.0, 0.0)),
  CameraSensorSpec("tesla_left_pillar", 90.0, TESLA_SIDE_W, TESLA_SIDE_H, (-0.85, 0.15, 1.30), (65.0, -3.0, 0.0)),
  CameraSensorSpec("tesla_right_pillar", 90.0, TESLA_SIDE_W, TESLA_SIDE_H, (0.85, 0.15, 1.30), (-65.0, -3.0, 0.0)),
  CameraSensorSpec("tesla_rear", 130.0, TESLA_SIDE_W, TESLA_SIDE_H, (0.0, -2.35, 0.95), (180.0, -8.0, 0.0)),
)


def comma_camera_specs(mount: MountConfig) -> tuple[CameraSensorSpec, CameraSensorSpec]:
  """Return comma four road & wide camera specs with MountConfig extrinsics applied."""
  pos = (float(mount.lateral_offset_m), 0.0, float(mount.height_m))
  hpr = (float(mount.yaw_deg), float(mount.pitch_deg), float(mount.roll_deg))
  return (
    CameraSensorSpec("rgb_road", 40.0, COMMA_W, COMMA_H, pos, hpr),
    CameraSensorSpec("rgb_wide", 120.0, COMMA_W, COMMA_H, pos, hpr),
  )


def apply_visual_conditions(rgb: np.ndarray, env: EnvironmentConfig, frame_idx: int = 0) -> np.ndarray:
  """Apply UAE weather, glare, night, and lane-marking wear effects to an HxWx3 uint8 RGB frame."""
  if (
    env.weather == "clear"
    and env.sun_glare_intensity <= 0.01
    and env.lane_marking_wear <= 0.05
    and env.ambient_lux >= 0.95
  ):
    return rgb

  img = rgb.astype(np.float32)
  h, w = img.shape[:2]

  # 1. Ambient illumination (night / dusk)
  if env.weather == "night" or env.ambient_lux < 0.85:
    gain = max(0.14, min(1.0, float(env.ambient_lux)))
    img *= gain
    # Simulate headlight cone illuminating lower center of road at night
    if env.weather == "night":
      yy = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None]
      xx = np.linspace(-1.0, 1.0, w, dtype=np.float32)[None, :]
      cone = np.clip((yy - 0.45) * 2.2, 0.0, 1.0) * np.exp(-2.5 * (xx ** 2))
      img += (cone[:, :, None] * 65.0)

  # 2. UAE sand haze / sandstorm / desert fog (warm ochre atmospheric veiling)
  if env.weather in ("sand_haze", "sandstorm", "desert_fog"):
    alpha = 0.25 if env.weather == "sand_haze" else (0.55 if env.weather == "sandstorm" else 0.48)
    vis_scale = float(np.clip(1.0 - env.visibility_m / 600.0, 0.15, 0.72))
    veil = max(alpha, vis_scale)
    tint = np.array([218.0, 185.0, 138.0], dtype=np.float32) if env.weather != "desert_fog" else np.array([205.0, 205.0, 200.0], dtype=np.float32)
    # Stronger veiling near horizon (upper-middle of frame)
    yy = np.linspace(0.9, 0.35, h, dtype=np.float32)[:, None, None]
    w_veil = np.clip(veil * yy, 0.0, 0.78)
    img = img * (1.0 - w_veil) + tint[None, None, :] * w_veil

  # 3. Low-sun desert glare (bloom near upper horizon)
  if env.sun_glare_intensity > 0.05:
    yy = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None]
    xx = np.linspace(-1.0, 1.0, w, dtype=np.float32)[None, :]
    cx = 0.25 if env.weather == "dawn_glare" else -0.25
    bloom = np.exp(-((xx - cx) ** 2 / 0.18 + (yy - 0.32) ** 2 / 0.06))
    glare_color = np.array([255.0, 235.0, 185.0], dtype=np.float32)
    img += (bloom[:, :, None] * float(env.sun_glare_intensity) * 140.0) * (glare_color / 255.0)

  # 4. Lane-marking wear / sand dusting on lower road surface
  if env.lane_marking_wear > 0.15:
    road_start = int(h * 0.55)
    dust_alpha = min(0.45, float(env.lane_marking_wear) * 0.48)
    sand_rgb = np.array([175.0, 158.0, 132.0], dtype=np.float32)
    # Reduce high-contrast white/yellow lane paint on lower road region
    img[road_start:] = img[road_start:] * (1.0 - dust_alpha) + sand_rgb[None, None, :] * dust_alpha

  # 5. Subtle sensor noise at night or sandstorm (deterministic per frame)
  if env.weather in ("night", "sandstorm"):
    rng = np.random.default_rng(10007 + frame_idx)
    sigma = 6.5 if env.weather == "night" else 4.5
    img += rng.normal(0.0, sigma, size=img.shape).astype(np.float32)

  return np.clip(img, 0.0, 255.0).astype(np.uint8)


class MultiCamPublisher:
  """Publishes extra Tesla HW4 side/rear camera metadata & side-vehicle tracks for feature/multicam.

  Sends lightweight UDP JSON packets (default 127.0.0.1:59420) so feature/multicam's
  side-camera ingestion daemon can consume live simulated Tesla repeater/pillar detections
  without blocking the 20 Hz MetaDrive/CARLA render loop.
  """

  def __init__(self, host: str = "127.0.0.1", port: int = 59420, enabled: bool = True):
    self.host = host
    self.port = port
    self.enabled = enabled
    self._sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM) if enabled else None
    self.frames_published = 0

  def publish_step(self, t_sim: float, camera_shapes: dict[str, tuple[int, int, int]],
                   side_tracks: list[dict[str, Any]]) -> None:
    if not self.enabled or self._sock is None:
      return
    payload = {
      "ts": time.time(),
      "t_sim": round(t_sim, 4),
      "cameras": {k: list(v) for k, v in camera_shapes.items()},
      "side_tracks": side_tracks,
    }
    try:
      self._sock.sendto(json.dumps(payload).encode("utf-8"), (self.host, self.port))
      self.frames_published += 1
    except OSError:
      pass

  def close(self) -> None:
    if self._sock is not None:
      try:
        self._sock.close()
      except OSError:
        pass
      self._sock = None
