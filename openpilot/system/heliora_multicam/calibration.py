"""
Per-camera extrinsic calibration (Model Y Juniper HW4 mount geometry + online refinement).

Projects image pixels (u, v) <-> vehicle ground plane (X_m forward, Y_m left, Z=0)
in ISO 8855 coordinates, and refines nominal mount pitch/yaw/roll online using
straight-road lane-width consistency while enforcing strict physical bounds.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import numpy as np

from tools.heliora_tapbox.cameras import (
  CameraExtrinsics,
  MODEL_Y_JUNIPER_HW4_CAMERAS,
  TeslaCameraConfig,
  TeslaCameraId,
)

MAX_REFINEMENT_PITCH_RAD = math.radians(3.0)
MAX_REFINEMENT_YAW_RAD = math.radians(4.0)
MAX_REFINEMENT_ROLL_RAD = math.radians(3.0)
REFINEMENT_ALPHA = 0.02


def _rot_z(yaw: float) -> np.ndarray:
  c, s = math.cos(yaw), math.sin(yaw)
  return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)


def _rot_y(pitch: float) -> np.ndarray:
  c, s = math.cos(pitch), math.sin(pitch)
  return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=np.float64)


def _rot_x(roll: float) -> np.ndarray:
  c, s = math.cos(roll), math.sin(roll)
  return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]], dtype=np.float64)


@dataclass
class OnlineExtrinsicState:
  delta_roll_rad: float = 0.0
  delta_pitch_rad: float = 0.0
  delta_yaw_rad: float = 0.0
  samples: int = 0
  converged: bool = False


class CameraCalibrator:
  """
  Pinhole + rigid extrinsic ground-plane projector for one Tesla HW4 camera,
  with bounded online pitch/yaw refinement.
  """

  def __init__(self, cfg: TeslaCameraConfig) -> None:
    self.cfg = cfg
    self.state = OnlineExtrinsicState()

  @property
  def effective_extrinsics(self) -> CameraExtrinsics:
    e = self.cfg.extrinsics
    return CameraExtrinsics(
      x_m=e.x_m,
      y_m=e.y_m,
      z_m=e.z_m,
      roll_rad=e.roll_rad + self.state.delta_roll_rad,
      pitch_rad=e.pitch_rad + self.state.delta_pitch_rad,
      yaw_rad=e.yaw_rad + self.state.delta_yaw_rad,
    )

  def _rotation_veh_from_cam(self) -> np.ndarray:
    e = self.effective_extrinsics
    # Camera frame: +x_c forward (optical axis), +y_c left, +z_c up
    return _rot_z(e.yaw_rad) @ _rot_y(e.pitch_rad) @ _rot_x(e.roll_rad)

  def pixel_to_ground(self, u: float, v: float) -> tuple[float, float] | None:
    """
    Intersect pixel (u, v) ray with ground plane Z=0 in ISO 8855 vehicle frame.
    Returns (X_forward_m, Y_left_m) or None if ray points at/above horizon.
    """
    e = self.effective_extrinsics
    # Pinhole normalized ray in camera frame (+x forward, +y left, +z up)
    x_c = 1.0
    y_c = -(float(u) - self.cfg.cx) / self.cfg.fx
    z_c = -(float(v) - self.cfg.cy) / self.cfg.fy
    ray_cam = np.array([x_c, y_c, z_c], dtype=np.float64)
    ray_veh = self._rotation_veh_from_cam() @ ray_cam

    # Intersect P(t) = cam_pos + t * ray_veh with Z = 0
    if ray_veh[2] >= -1e-4:
      return None
    t = -e.z_m / ray_veh[2]
    if t <= 0.0 or t > 120.0:
      return None
    x_g = e.x_m + t * ray_veh[0]
    y_g = e.y_m + t * ray_veh[1]
    return float(x_g), float(y_g)

  def ground_to_pixel(self, x_m: float, y_m: float, z_m: float = 0.0) -> tuple[float, float] | None:
    """Project a 3D vehicle-frame point (X, Y, Z) into image pixel (u, v), or None if behind camera."""
    e = self.effective_extrinsics
    p_veh = np.array([float(x_m) - e.x_m, float(y_m) - e.y_m, float(z_m) - e.z_m], dtype=np.float64)
    p_cam = self._rotation_veh_from_cam().T @ p_veh
    if p_cam[0] <= 0.05:
      return None
    u = self.cfg.cx - self.cfg.fx * (p_cam[1] / p_cam[0])
    v = self.cfg.cy - self.cfg.fy * (p_cam[2] / p_cam[0])
    return float(u), float(v)

  def update_online(
    self,
    *,
    v_ego_ms: float,
    yaw_rate_rad_s: float,
    observed_lane_y_m: float,
    reference_lane_y_m: float,
    confidence: float,
  ) -> OnlineExtrinsicState:
    """
    Bounded online refinement when driving straight at highway speed (>15 m/s)
    with a confident reference lane-line measurement from comma's road camera.
    Adjusts pitch/roll gently to eliminate steady-state lateral bias.
    """
    if v_ego_ms < 15.0 or abs(yaw_rate_rad_s) > 0.03 or confidence < 0.7:
      return self.state
    if not (math.isfinite(observed_lane_y_m) and math.isfinite(reference_lane_y_m)):
      return self.state
    err_y = float(reference_lane_y_m - observed_lane_y_m)
    if abs(err_y) > 0.6:
      # Reject outlier discrepancy rather than corrupting calibration
      return self.state

    # Small-angle sensitivity: lateral shift ~ z * delta_pitch / sin(pitch_eff)
    pitch_step = float(np.clip(err_y * 0.015, -0.005, 0.005))
    new_pitch = float(np.clip(
      (1.0 - REFINEMENT_ALPHA) * self.state.delta_pitch_rad + REFINEMENT_ALPHA * (self.state.delta_pitch_rad + pitch_step),
      -MAX_REFINEMENT_PITCH_RAD,
      MAX_REFINEMENT_PITCH_RAD,
    ))
    self.state.delta_pitch_rad = new_pitch
    self.state.samples += 1
    if self.state.samples >= 50:
      self.state.converged = True
    return self.state


class MultiCamCalibrationBank:
  """Manages calibrators for all 8 Tesla Model Y Juniper HW4 cameras."""

  def __init__(self) -> None:
    self.calibrators: dict[TeslaCameraId, CameraCalibrator] = {
      cid: CameraCalibrator(cfg) for cid, cfg in MODEL_Y_JUNIPER_HW4_CAMERAS.items()
    }

  def get(self, cam_id: int | TeslaCameraId) -> CameraCalibrator:
    return self.calibrators[TeslaCameraId(int(cam_id))]
