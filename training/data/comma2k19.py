"""comma2k19 data loader producing openpilot 1.0 Scarab inputs & ground-truth trajectory targets.

Licence: comma2k19 is MIT-licensed (https://github.com/commaai/comma2k19).

Coordinate conventions:
- comma2k19 global_pose stores ECEF positions (N, 3), ECEF velocities (N, 3),
  and device-to-ECEF quaternions (N, 4) in [w, x, y, z] order.
- openpilot ego/device frame: +x forward, +y right, +z down (NED-like local frame).
- Model plan horizon: 33 non-uniform timestamps T_IDXS = [10.0 * (i / 32)^2 for i in range(33)],
  15 channels per step: pos(3), vel(3), acc(3), euler(3), orient_rate(3).
- Model vision input: new_img [2, 6, 128, 256] uint8 (2 cameras x 6 YUV420 planar channels).
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import subprocess
from typing import Iterator

import numpy as np
from scipy.spatial.transform import Rotation

IDX_N = 33
T_IDXS = np.array([10.0 * ((i / 32.0) ** 2) for i in range(IDX_N)], dtype=np.float32)
PLAN_WIDTH = 15
DESIRE_LEN = 8
MODEL_W = 512
MODEL_H = 256


@dataclass
class SegmentSample:
  segment_id: str
  frame_idx: int
  new_img: np.ndarray          # [2, 6, 128, 256] uint8
  desire: np.ndarray           # [8] float32
  traffic_convention: np.ndarray  # [1, 2] float32
  action_t: np.ndarray         # [1, 2] float32
  target_plan: np.ndarray      # [33, 15] float32
  target_action: np.ndarray    # [2] float32 (desired_lat_accel, desired_long_accel)
  v_ego: float
  emit: bool = True            # False = advance temporal state only (frame_stride skip)


def yuv420p_to_openpilot_6ch(y_plane: np.ndarray, u_plane: np.ndarray, v_plane: np.ndarray) -> np.ndarray:
  """Pack (256, 512) Y and (128, 256) U, V into openpilot's (6, 128, 256) uint8 tensor."""
  out = np.empty((6, 128, 256), dtype=np.uint8)
  out[0] = y_plane[0::2, 0::2]
  out[1] = y_plane[1::2, 0::2]
  out[2] = y_plane[0::2, 1::2]
  out[3] = y_plane[1::2, 1::2]
  out[4] = u_plane
  out[5] = v_plane
  return out


def decode_hevc_yuv420p(video_path: Path, max_frames: int | None = None) -> np.ndarray:
  """Decode video.hevc via ffmpeg to resized 512x256 YUV420p frames packed as (N, 6, 128, 256) uint8."""
  cmd = [
    "ffmpeg", "-v", "error",
    "-i", str(video_path),
    "-vf", f"scale={MODEL_W}:{MODEL_H}",
    "-pix_fmt", "yuv420p",
    "-f", "rawvideo",
  ]
  if max_frames is not None:
    cmd += ["-frames:v", str(max_frames)]
  cmd.append("-")

  proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True)
  raw = proc.stdout
  frame_bytes = MODEL_W * MODEL_H * 3 // 2
  n_frames = len(raw) // frame_bytes
  if n_frames == 0:
    raise RuntimeError(f"ffmpeg decoded 0 frames from {video_path}")

  buf = np.frombuffer(raw[:n_frames * frame_bytes], dtype=np.uint8)
  y_sz = MODEL_W * MODEL_H
  uv_sz = (MODEL_W // 2) * (MODEL_H // 2)

  frames = np.empty((n_frames, 6, 128, 256), dtype=np.uint8)
  for i in range(n_frames):
    base = i * frame_bytes
    y = buf[base : base + y_sz].reshape(MODEL_H, MODEL_W)
    u = buf[base + y_sz : base + y_sz + uv_sz].reshape(MODEL_H // 2, MODEL_W // 2)
    v = buf[base + y_sz + uv_sz : base + y_sz + 2 * uv_sz].reshape(MODEL_H // 2, MODEL_W // 2)
    frames[i] = yuv420p_to_openpilot_6ch(y, u, v)
  return frames


def _quat_wxyz_to_rot(q_wxyz: np.ndarray) -> Rotation:
  # scipy Rotation.from_quat expects [x, y, z, w]
  q_xyzw = np.concatenate([q_wxyz[..., 1:4], q_wxyz[..., 0:1]], axis=-1)
  return Rotation.from_quat(q_xyzw)


def compute_ego_targets_from_poses(
  positions: np.ndarray,
  orientations_wxyz: np.ndarray,
  velocities: np.ndarray,
  times: np.ndarray,
  frame_idx: int,
  action_t: tuple[float, float] = (0.2, 0.2),
) -> tuple[np.ndarray, np.ndarray, float] | None:
  """Compute 33-point local-frame plan [33, 15] and action [2] for frame_idx.

  Returns None if insufficient future horizon (< 10.0s remaining).
  """
  t0 = float(times[frame_idx])
  if times[-1] - t0 < float(T_IDXS[-1]):
    return None

  p0 = positions[frame_idx]
  r0 = _quat_wxyz_to_rot(orientations_wxyz[frame_idx])
  r0_inv = r0.inv()

  target_times = t0 + T_IDXS
  # Interpolate ECEF positions and velocities at T_IDXS
  p_fut = np.stack([np.interp(target_times, times, positions[:, c]) for c in range(3)], axis=-1)
  v_fut = np.stack([np.interp(target_times, times, velocities[:, c]) for c in range(3)], axis=-1)

  # Transform into current ego frame
  pos_local = r0_inv.apply(p_fut - p0).astype(np.float32)
  vel_local = r0_inv.apply(v_fut).astype(np.float32)

  # Finite-difference acceleration in local frame
  acc_local = np.gradient(vel_local, T_IDXS, axis=0, edge_order=1).astype(np.float32)
  acc_local = np.clip(acc_local, -10.0, 10.0)

  # Relative orientation euler angles (roll, pitch, yaw) at each future timestamp
  nearest_idxs = np.clip(np.searchsorted(times, target_times), 0, len(times) - 1)
  r_fut = _quat_wxyz_to_rot(orientations_wxyz[nearest_idxs])
  r_rel = r0_inv * r_fut
  euler_local = r_rel.as_euler("xyz", degrees=False).astype(np.float32)
  orient_rate = np.gradient(euler_local, T_IDXS, axis=0, edge_order=1).astype(np.float32)
  orient_rate = np.clip(orient_rate, -2.0, 2.0)

  plan = np.concatenate([pos_local, vel_local, acc_local, euler_local, orient_rate], axis=-1)

  # Desired lateral and longitudinal acceleration at action_t
  v_ego = float(np.linalg.norm(vel_local[0]))
  lat_t, long_t = action_t
  yaw_rate_t = float(np.interp(lat_t, T_IDXS, orient_rate[:, 2]))
  v_at_lat_t = float(np.interp(lat_t, T_IDXS, vel_local[:, 0]))
  desired_lat_accel = float(np.clip(v_at_lat_t * yaw_rate_t, -5.0, 5.0))
  desired_long_accel = float(np.clip(np.interp(long_t, T_IDXS, acc_local[:, 0]), -6.0, 4.0))
  action = np.array([desired_lat_accel, desired_long_accel], dtype=np.float32)

  return plan, action, v_ego


def find_comma2k19_segments(root: Path) -> list[Path]:
  """Recursively locate all comma2k19 segment directories containing video.hevc and global_pose/."""
  root = Path(root)
  segs = []
  for vid in sorted(root.rglob("video.hevc")):
    seg_dir = vid.parent
    if (seg_dir / "global_pose" / "frame_positions").exists():
      segs.append(seg_dir)
  return segs


def iter_comma2k19_segment(
  seg_dir: Path,
  max_frames: int = 600,
  frame_stride: int = 1,
  traffic_convention: tuple[float, float] = (1.0, 0.0),
  action_t: tuple[float, float] = (0.2, 0.2),
) -> Iterator[SegmentSample]:
  """Yield calibrated openpilot 1.0 inputs + ground-truth targets for one comma2k19 segment."""
  gp = seg_dir / "global_pose"
  positions = np.load(gp / "frame_positions")
  orientations = np.load(gp / "frame_orientations")
  velocities = np.load(gp / "frame_velocities")
  times = np.load(gp / "frame_times")

  # Need at least 10 seconds beyond max_frames for ground-truth trajectory
  n_total = min(len(times), len(positions), len(orientations), len(velocities))
  n_decode = min(n_total, max_frames) if max_frames is not None else n_total
  frames_6ch = decode_hevc_yuv420p(seg_dir / "video.hevc", max_frames=n_decode)
  n_usable = min(len(frames_6ch), n_total)

  tc = np.array([list(traffic_convention)], dtype=np.float32)
  at = np.array([list(action_t)], dtype=np.float32)
  desire = np.zeros((DESIRE_LEN,), dtype=np.float32)
  # Include the route folder so Chunk_N/route/seg stays unique across chunks.
  seg_id = "/".join(seg_dir.parts[-3:])
  stride = max(1, frame_stride)

  # Yield every decoded frame so Scarab's 20 Hz temporal queues stay aligned.
  # Callers must extractor.step() / sess.run() on every sample, and keep only emit=True.
  for idx in range(0, n_usable):
    res = compute_ego_targets_from_poses(positions, orientations, velocities, times, idx, action_t)
    if res is None:
      break
    plan, action, v_ego = res
    # Populate both road and wide camera slots [2, 6, 128, 256]
    dual_img = np.stack([frames_6ch[idx], frames_6ch[idx]], axis=0)
    yield SegmentSample(
      segment_id=seg_id,
      frame_idx=idx,
      new_img=dual_img,
      desire=desire,
      traffic_convention=tc,
      action_t=at,
      target_plan=plan,
      target_action=action,
      v_ego=v_ego,
      emit=(idx % stride == 0),
    )


def iter_synthetic_samples(
  num_frames: int = 80,
  seed: int = 42,
  traffic_convention: tuple[float, float] = (1.0, 0.0),
  action_t: tuple[float, float] = (0.2, 0.2),
) -> Iterator[SegmentSample]:
  """Deterministic synthetic driving samples for offline unit tests and CI."""
  rng = np.random.default_rng(seed)
  tc = np.array([list(traffic_convention)], dtype=np.float32)
  at = np.array([list(action_t)], dtype=np.float32)
  desire = np.zeros((DESIRE_LEN,), dtype=np.float32)

  for idx in range(num_frames):
    v = float(15.0 + 5.0 * np.sin(idx * 0.05))
    curv = float(0.002 * np.sin(idx * 0.08))
    lon_a = float(0.4 * np.cos(idx * 0.05))

    t = T_IDXS
    x = v * t + 0.5 * lon_a * (t ** 2)
    y = 0.5 * curv * (x ** 2)
    z = np.zeros_like(t)
    vx = v + lon_a * t
    vy = curv * x * vx
    vz = np.zeros_like(t)
    ax = np.full_like(t, lon_a)
    ay = curv * (vx ** 2)
    az = np.zeros_like(t)
    yaw = curv * x
    yaw_rate = curv * vx
    euler = np.stack([np.zeros_like(t), np.zeros_like(t), yaw], axis=-1)
    orate = np.stack([np.zeros_like(t), np.zeros_like(t), yaw_rate], axis=-1)
    plan = np.concatenate([
      np.stack([x, y, z], axis=-1),
      np.stack([vx, vy, vz], axis=-1),
      np.stack([ax, ay, az], axis=-1),
      euler,
      orate,
    ], axis=-1).astype(np.float32)

    action = np.array([curv * (v ** 2), lon_a], dtype=np.float32)
    img = rng.integers(60, 195, size=(2, 6, 128, 256), dtype=np.uint8)
    yield SegmentSample(
      segment_id=f"synthetic_{idx // 40}",
      frame_idx=idx,
      new_img=img,
      desire=desire,
      traffic_convention=tc,
      action_t=at,
      target_plan=plan,
      target_action=action,
      v_ego=v,
    )
