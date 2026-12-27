"""Shared helpers for real-log scene loaders."""
from __future__ import annotations

import math
import os
from pathlib import Path

import numpy as np

from tools.heliora_sim.realworld.scene import AgentTrack, RealScene, ecef_to_enu

DATA_ROOT = Path(os.environ.get("HELIORA_DATA_ROOT", "/home/ubuntu/heliora-data"))


def yaw_from_quat_wxyz(qw: float, qx: float, qy: float, qz: float) -> float:
  return math.atan2(2.0 * (qw * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz))


def yaw_from_quat_xyzw(q: np.ndarray) -> float:
  qx, qy, qz, qw = [float(v) for v in q[:4]]
  return yaw_from_quat_wxyz(qw, qx, qy, qz)


def latlon_to_enu(lat: np.ndarray, lon: np.ndarray, alt: np.ndarray | None = None) -> np.ndarray:
  lat = np.asarray(lat, dtype=np.float64)
  lon = np.asarray(lon, dtype=np.float64)
  if alt is None:
    alt = np.zeros_like(lat)
  else:
    alt = np.asarray(alt, dtype=np.float64)
  lat0 = math.radians(float(lat[0]))
  lon0 = math.radians(float(lon[0]))
  r = 6378137.0
  x = np.radians(lon - lon[0]) * math.cos(lat0) * r
  y = np.radians(lat - lat[0]) * r
  z = alt - alt[0]
  return np.stack([x, y, z], axis=1)


def downsample_xy(xy: np.ndarray, min_step_m: float = 1.0) -> np.ndarray:
  pts = np.asarray(xy, dtype=np.float64)[:, :2]
  if len(pts) <= 2:
    return pts
  keep = [0]
  for i in range(1, len(pts)):
    if float(np.linalg.norm(pts[i] - pts[keep[-1]])) >= min_step_m:
      keep.append(i)
  if keep[-1] != len(pts) - 1:
    keep.append(len(pts) - 1)
  return pts[np.array(keep)]


def speeds_from_xy(t: np.ndarray, xy: np.ndarray) -> np.ndarray:
  t = np.asarray(t, dtype=np.float64)
  xy = np.asarray(xy, dtype=np.float64)
  v = np.zeros(len(t), dtype=np.float64)
  if len(t) < 2:
    return v
  dt = np.diff(t)
  dt = np.maximum(dt, 1e-3)
  ds = np.linalg.norm(np.diff(xy, axis=0), axis=1)
  v[1:] = ds / dt
  v[0] = v[1]
  return v


def make_track(agent_id: str, t: np.ndarray, x: np.ndarray, y: np.ndarray,
               yaw: np.ndarray | None = None, v: np.ndarray | None = None,
               length_m: float = 4.6, width_m: float = 1.9, kind: str = "car") -> AgentTrack:
  t = np.asarray(t, dtype=np.float64)
  x = np.asarray(x, dtype=np.float64)
  y = np.asarray(y, dtype=np.float64)
  if yaw is None:
    yaw = np.zeros(len(t), dtype=np.float64)
    if len(t) >= 2:
      yaw[:-1] = np.arctan2(np.diff(y), np.diff(x))
      yaw[-1] = yaw[-2]
  else:
    yaw = np.asarray(yaw, dtype=np.float64)
  if v is None:
    v = speeds_from_xy(t, np.stack([x, y], axis=1))
  else:
    v = np.asarray(v, dtype=np.float64)
  return AgentTrack(
    agent_id=str(agent_id), t=t, x=x, y=y, yaw=yaw, v=v,
    length_m=float(length_m), width_m=float(width_m), kind=kind,
  )


def scene_from_ego(scene_id: str, source: str, t: np.ndarray, xy: np.ndarray,
                   yaw: np.ndarray, v: np.ndarray, agents: list[AgentTrack],
                   video_path: Path | None = None, tags: list[str] | None = None,
                   notes: str = "", lane_width_m: float = 3.65) -> RealScene | None:
  t = np.asarray(t, dtype=np.float64)
  xy = np.asarray(xy, dtype=np.float64)[:, :2]
  if len(t) < 8 or len(xy) < 8:
    return None
  t = t - t[0]
  duration = float(t[-1])
  if duration < 4.0:
    return None
  center = downsample_xy(xy, 1.2)
  if float(np.linalg.norm(center[-1] - center[0])) < 12.0:
    return None
  return RealScene(
    scene_id=scene_id,
    source=source,
    duration_s=duration,
    centerline_xy=center,
    lane_width_m=lane_width_m,
    ego_t=t,
    ego_xy=xy,
    ego_yaw=np.asarray(yaw, dtype=np.float64),
    ego_v=np.asarray(v, dtype=np.float64),
    agents=agents,
    video_path=video_path,
    tags=list(tags or []),
    notes=notes,
  )


def ecef_pose_to_scene_arrays(positions: np.ndarray, orientations: np.ndarray,
                             times: np.ndarray, velocities: np.ndarray | None = None
                             ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
  enu = ecef_to_enu(positions)
  xy = enu[:, :2]
  t = np.asarray(times, dtype=np.float64)
  t = t - t[0]
  yaw = np.array([yaw_from_quat_xyzw(q) for q in orientations], dtype=np.float64)
  if velocities is not None:
    v = np.linalg.norm(np.asarray(velocities, dtype=np.float64)[:, :2], axis=1)
  else:
    v = speeds_from_xy(t, xy)
  return t, xy, yaw, v
