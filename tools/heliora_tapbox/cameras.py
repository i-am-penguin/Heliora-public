"""
Tesla Model Y Juniper (2026, HW4) 8-camera configuration and physical mount geometry.

Sensor: Sony IMX963 (5.43 MP, 2896x1876, 12-bit RAW, ~36 Hz native).
Coordinate frame: ISO 8855 vehicle frame (origin at rear-axle ground projection):
  +X = forward (m), +Y = left (m), +Z = up (m).
  roll/pitch/yaw in radians (Z-Y-X Euler, vehicle -> camera optical axis +X_cam forward).

Note: openpilot modelV2 uses +Y = right (NED-like lateral), so fusion helpers explicitly
convert between ISO 8855 (+Y left) and openpilot (+Y right) at module boundaries.
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum
import math


class TeslaCameraId(IntEnum):
  FRONT_MAIN = 0
  FRONT_WIDE = 1
  PILLAR_LEFT = 2
  PILLAR_RIGHT = 3
  REPEATER_LEFT = 4
  REPEATER_RIGHT = 5
  REAR = 6
  FRONT_BUMPER = 7


@dataclass(frozen=True)
class CameraExtrinsics:
  """Nominal physical mounting pose in vehicle frame (origin = rear axle on ground)."""
  x_m: float
  y_m: float      # +left, -right (ISO 8855)
  z_m: float      # height above ground
  roll_rad: float
  pitch_rad: float  # positive = pitched down
  yaw_rad: float    # +CCW (left), -CW (right); pi = rear-facing


@dataclass(frozen=True)
class TeslaCameraConfig:
  cam_id: TeslaCameraId
  name: str
  v4l2_device: str
  native_width: int
  native_height: int
  stream_width: int
  stream_height: int
  target_fps: float
  hfov_deg: float
  vfov_deg: float
  extrinsics: CameraExtrinsics
  vision_stream_id: int  # Maps to openpilot.cereal.visionipc.VisionStreamType
  role: str              # Driving role: lane_side, bsm_adjacent, rear_approach, front_aux

  @property
  def fx(self) -> float:
    return (self.stream_width * 0.5) / math.tan(math.radians(self.hfov_deg * 0.5))

  @property
  def fy(self) -> float:
    return (self.stream_height * 0.5) / math.tan(math.radians(self.vfov_deg * 0.5))

  @property
  def cx(self) -> float:
    return self.stream_width * 0.5

  @property
  def cy(self) -> float:
    return self.stream_height * 0.5


# Model Y Juniper (2026, Shanghai HW4) approximate dimensions:
# Wheelbase: 2.890 m, Width (body): 1.921 m (mirrors 2.129 m), Height: 1.624 m, Length: 4.797 m
MODEL_Y_JUNIPER_HW4_CAMERAS: dict[TeslaCameraId, TeslaCameraConfig] = {
  TeslaCameraId.FRONT_MAIN: TeslaCameraConfig(
    cam_id=TeslaCameraId.FRONT_MAIN,
    name="front_main",
    v4l2_device="/dev/video0",
    native_width=2896,
    native_height=1876,
    stream_width=960,
    stream_height=600,
    target_fps=20.0,
    hfov_deg=50.0,
    vfov_deg=33.0,
    extrinsics=CameraExtrinsics(x_m=2.12, y_m=0.04, z_m=1.42, roll_rad=0.0, pitch_rad=0.015, yaw_rad=0.0),
    vision_stream_id=10,
    role="front_aux",
  ),
  TeslaCameraId.FRONT_WIDE: TeslaCameraConfig(
    cam_id=TeslaCameraId.FRONT_WIDE,
    name="front_wide",
    v4l2_device="/dev/video1",
    native_width=2896,
    native_height=1876,
    stream_width=960,
    stream_height=600,
    target_fps=20.0,
    hfov_deg=120.0,
    vfov_deg=78.0,
    extrinsics=CameraExtrinsics(x_m=2.12, y_m=-0.04, z_m=1.42, roll_rad=0.0, pitch_rad=0.025, yaw_rad=0.0),
    vision_stream_id=11,
    role="front_aux",
  ),
  TeslaCameraId.PILLAR_LEFT: TeslaCameraConfig(
    cam_id=TeslaCameraId.PILLAR_LEFT,
    name="pillar_left",
    v4l2_device="/dev/video2",
    native_width=2896,
    native_height=1876,
    stream_width=640,
    stream_height=400,
    target_fps=20.0,
    hfov_deg=85.0,
    vfov_deg=56.0,
    extrinsics=CameraExtrinsics(x_m=1.48, y_m=0.92, z_m=1.22, roll_rad=0.0, pitch_rad=0.08, yaw_rad=math.radians(68.0)),
    vision_stream_id=6,
    role="bsm_adjacent",
  ),
  TeslaCameraId.PILLAR_RIGHT: TeslaCameraConfig(
    cam_id=TeslaCameraId.PILLAR_RIGHT,
    name="pillar_right",
    v4l2_device="/dev/video3",
    native_width=2896,
    native_height=1876,
    stream_width=640,
    stream_height=400,
    target_fps=20.0,
    hfov_deg=85.0,
    vfov_deg=56.0,
    extrinsics=CameraExtrinsics(x_m=1.48, y_m=-0.92, z_m=1.22, roll_rad=0.0, pitch_rad=0.08, yaw_rad=math.radians(-68.0)),
    vision_stream_id=7,
    role="bsm_adjacent",
  ),
  TeslaCameraId.REPEATER_LEFT: TeslaCameraConfig(
    cam_id=TeslaCameraId.REPEATER_LEFT,
    name="repeater_left",
    v4l2_device="/dev/video4",
    native_width=2896,
    native_height=1876,
    stream_width=640,
    stream_height=400,
    target_fps=20.0,
    hfov_deg=80.0,
    vfov_deg=52.0,
    extrinsics=CameraExtrinsics(x_m=2.55, y_m=0.95, z_m=0.84, roll_rad=0.0, pitch_rad=0.14, yaw_rad=math.radians(152.0)),
    vision_stream_id=4,
    role="lane_side",
  ),
  TeslaCameraId.REPEATER_RIGHT: TeslaCameraConfig(
    cam_id=TeslaCameraId.REPEATER_RIGHT,
    name="repeater_right",
    v4l2_device="/dev/video5",
    native_width=2896,
    native_height=1876,
    stream_width=640,
    stream_height=400,
    target_fps=20.0,
    hfov_deg=80.0,
    vfov_deg=52.0,
    extrinsics=CameraExtrinsics(x_m=2.55, y_m=-0.95, z_m=0.84, roll_rad=0.0, pitch_rad=0.14, yaw_rad=math.radians(-152.0)),
    vision_stream_id=5,
    role="lane_side",
  ),
  TeslaCameraId.REAR: TeslaCameraConfig(
    cam_id=TeslaCameraId.REAR,
    name="rear",
    v4l2_device="/dev/video6",
    native_width=2896,
    native_height=1876,
    stream_width=640,
    stream_height=400,
    target_fps=20.0,
    hfov_deg=120.0,
    vfov_deg=78.0,
    extrinsics=CameraExtrinsics(x_m=-0.96, y_m=0.0, z_m=0.98, roll_rad=0.0, pitch_rad=0.18, yaw_rad=math.pi),
    vision_stream_id=8,
    role="rear_approach",
  ),
  TeslaCameraId.FRONT_BUMPER: TeslaCameraConfig(
    cam_id=TeslaCameraId.FRONT_BUMPER,
    name="front_bumper",
    v4l2_device="/dev/video7",
    native_width=2896,
    native_height=1876,
    stream_width=640,
    stream_height=400,
    target_fps=20.0,
    hfov_deg=140.0,
    vfov_deg=90.0,
    extrinsics=CameraExtrinsics(x_m=3.82, y_m=0.0, z_m=0.46, roll_rad=0.0, pitch_rad=0.22, yaw_rad=0.0),
    vision_stream_id=9,
    role="front_aux",
  ),
}

# Priority subset for live driving when USB-C Ethernet bandwidth or Jetson CSI lanes are constrained
LIVE_DRIVING_PRIORITY_CAMERAS: tuple[TeslaCameraId, ...] = (
  TeslaCameraId.REPEATER_LEFT,
  TeslaCameraId.REPEATER_RIGHT,
  TeslaCameraId.PILLAR_LEFT,
  TeslaCameraId.PILLAR_RIGHT,
  TeslaCameraId.REAR,
  TeslaCameraId.FRONT_BUMPER,
  TeslaCameraId.FRONT_WIDE,
  TeslaCameraId.FRONT_MAIN,
)
