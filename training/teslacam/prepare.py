"""Training-pipeline hook implementation: TeslaCam folder -> comma2k19-style segments.

training/data/teslacam_hook.py (training/pipeline) imports this module and calls

    prepare_teslacam(src: Path, dst: Path) -> int

The training scripts (training/train.py, training/evaluate.py) discover extra data with
training.data.comma2k19.find_comma2k19_segments, i.e. folders holding
    <dst>/<session>/0/video.hevc
    <dst>/<session>/0/global_pose/{frame_positions,frame_orientations,frame_velocities,frame_times}
so this writes exactly that layout (front camera, HEVC) and returns the number of segments.
The richer openpilot-format samples (npz with side cameras, flags, desires) are written to
<dst>/_heliora_samples/ for training.teslacam.dataset.iter_teslacam_samples.

global_pose conventions (comma2k19): ECEF positions/velocities (N, 3), device-to-ECEF
quaternions (N, 4) in [w, x, y, z]; device frame +x forward, +y right, +z down.
"""
from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

import numpy as np

from training.teslacam.ingest import group_into_sessions, scan_teslacam, write_manifest
from training.teslacam.samples import BuildOptions, build_session_samples

WGS84_A = 6378137.0
WGS84_E2 = 6.69437999014e-3


def geodetic_to_ecef(lat_deg: np.ndarray, lon_deg: np.ndarray, h: np.ndarray | float = 0.0) -> np.ndarray:
  lat = np.radians(lat_deg)
  lon = np.radians(lon_deg)
  n = WGS84_A / np.sqrt(1 - WGS84_E2 * np.sin(lat) ** 2)
  x = (n + h) * np.cos(lat) * np.cos(lon)
  y = (n + h) * np.cos(lat) * np.sin(lon)
  z = (n * (1 - WGS84_E2) + h) * np.sin(lat)
  return np.stack([x, y, z], axis=-1)


def _ned_from_ecef(lat0: float, lon0: float) -> np.ndarray:
  """Rows: north, east, down unit vectors expressed in ECEF."""
  la, lo = np.radians(lat0), np.radians(lon0)
  north = [-np.sin(la) * np.cos(lo), -np.sin(la) * np.sin(lo), np.cos(la)]
  east = [-np.sin(lo), np.cos(lo), 0.0]
  down = [-np.cos(la) * np.cos(lo), -np.cos(la) * np.sin(lo), -np.sin(la)]
  return np.array([north, east, down])


def _rot_to_quat_wxyz(R: np.ndarray) -> np.ndarray:
  from scipy.spatial.transform import Rotation
  q = Rotation.from_matrix(R).as_quat()  # x, y, z, w
  out = np.concatenate([q[..., 3:4], q[..., 0:3]], axis=-1)
  # keep sign continuous
  for i in range(1, len(out)):
    if np.dot(out[i], out[i - 1]) < 0:
      out[i] = -out[i]
  return out


def trajectory_to_global_pose(north: np.ndarray, east: np.ndarray, yaw: np.ndarray, speed: np.ndarray,
                             lat0: float, lon0: float) -> dict[str, np.ndarray]:
  """Local (north, east) trajectory + right-positive yaw from north -> comma2k19 global_pose arrays."""
  ned = np.stack([north, east, np.zeros_like(north)], axis=-1)
  R_ne = _ned_from_ecef(lat0, lon0)            # ned -> ecef (rows are ned axes in ecef, so ecef = ned_vec @ R)
  origin = geodetic_to_ecef(np.array(lat0), np.array(lon0))
  pos = origin + ned @ R_ne
  cy, sy = np.cos(yaw), np.sin(yaw)
  # device axes in NED: x fwd = (cos, sin, 0), y right = (-sin, cos, 0), z down = (0, 0, 1)
  n = len(yaw)
  R_ned_from_dev = np.zeros((n, 3, 3))
  R_ned_from_dev[:, :, 0] = np.stack([cy, sy, np.zeros(n)], axis=-1)
  R_ned_from_dev[:, :, 1] = np.stack([-sy, cy, np.zeros(n)], axis=-1)
  R_ned_from_dev[:, :, 2] = np.array([0.0, 0.0, 1.0])
  R_ecef_from_ned = R_ne.T
  R = np.einsum("ij,njk->nik", R_ecef_from_ned, R_ned_from_dev)
  quat = _rot_to_quat_wxyz(R)
  fwd_ecef = R[:, :, 0]
  vel = fwd_ecef * np.asarray(speed, float)[:, None]
  return {"frame_positions": pos, "frame_orientations": quat, "frame_velocities": vel}


def _concat_front_to_hevc(paths: list[Path], dst: Path) -> None:
  dst.parent.mkdir(parents=True, exist_ok=True)
  lst = dst.parent / "concat.txt"
  lst.write_text("".join(f"file '{p.resolve().as_posix()}'\n" for p in paths))
  tmp = dst.with_name("video.partial.hevc")
  cmd = ["ffmpeg", "-v", "error", "-y", "-f", "concat", "-safe", "0", "-i", str(lst),
         "-an", "-c:v", "libx265", "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p",
         "-x265-params", "log-level=error", "-f", "hevc", str(tmp)]
  subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
  os.replace(tmp, dst)
  lst.unlink(missing_ok=True)


def prepare_teslacam(src: str | Path, dst: str | Path, opts: BuildOptions | None = None) -> int:
  """Convert a TeslaCam USB folder into comma2k19-style segments under dst. Returns segment count."""
  src, dst = Path(src), Path(dst)
  opts = opts or BuildOptions()
  dst.mkdir(parents=True, exist_ok=True)
  groups = scan_teslacam(src)
  write_manifest(groups, dst / "teslacam_manifest.json")
  sample_dir = dst / "_heliora_samples"
  sessions_meta = []
  n_segments = 0
  for sess in group_into_sessions(groups):
    if not any(g.has_front for g in sess):
      continue
    meta = build_session_samples(sess, sample_dir, opts)
    sessions_meta.append(meta)
    traj_file = sample_dir / f"{meta['session_id']}.traj.npz"
    if not traj_file.exists():
      continue
    with np.load(traj_file) as tr:
      t = tr["t_session"]
      if len(t) < 2:
        continue
      gp = trajectory_to_global_pose(tr["north"], tr["east"], tr["yaw"], tr["speed"], *meta["origin_lat_lon"])
      gids = tr["group_id"]
      fidx = tr["frame_idx"]
    # front clips in telemetry order (session_telemetry skips missing/unreadable front clips)
    by_gid = {g.group_id: g for g in sess}
    order: list[str] = []
    for gid in gids:
      if gid not in order:
        order.append(str(gid))
    paths = [Path(by_gid[g].clips["front"].path) for g in order]
    seg = dst / meta["session_id"] / "0"
    (seg / "global_pose").mkdir(parents=True, exist_ok=True)
    _concat_front_to_hevc(paths, seg / "video.hevc")
    gp["frame_times"] = np.asarray(t, dtype=np.float64)
    for name, arr in gp.items():
      # comma2k19 stores these without a .npy suffix; np.save would append one
      with open(seg / "global_pose" / name, "wb") as fh:
        np.save(fh, np.asarray(arr))
    (seg / "teslacam_meta.json").write_text(json.dumps({**meta, "front_clips": [str(p) for p in paths],
                                                        "n_pose_frames": int(len(t)),
                                                        "frames_per_group": {g: int((gids == g).sum()) for g in order}},
                                                       indent=2))
    n_segments += 1
    del fidx
  (sample_dir / "sessions.json").write_text(json.dumps(sessions_meta, indent=2))
  return n_segments
