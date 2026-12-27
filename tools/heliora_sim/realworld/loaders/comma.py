"""comma2k19, commaVQ inventory, and Tesla process-replay loaders."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from tools.heliora_sim.realworld.loaders.common import (
  DATA_ROOT, ecef_pose_to_scene_arrays, latlon_to_enu, make_track, scene_from_ego, speeds_from_xy,
)
from tools.heliora_sim.realworld.scene import RealScene


def load_comma2k19_segment(seg_dir: Path) -> RealScene | None:
  pose = seg_dir / "global_pose"
  pos_p = pose / "frame_positions"
  if not pos_p.exists():
    return None
  positions = np.load(pos_p)
  orientations = np.load(pose / "frame_orientations")
  times = np.load(pose / "frame_times")
  velocities = np.load(pose / "frame_velocities") if (pose / "frame_velocities").exists() else None
  t, xy, yaw, v = ecef_pose_to_scene_arrays(positions, orientations, times, velocities)
  video = seg_dir / "video.hevc"
  return scene_from_ego(
    scene_id=f"comma2k19_{seg_dir.parent.name}_{seg_dir.name}",
    source="comma2k19",
    t=t, xy=xy, yaw=yaw, v=v, agents=[],
    video_path=video if video.exists() else None,
    tags=["comma2k19", "highway"],
  )


def discover_comma2k19(root: Path | None = None, limit: int = 80) -> list[RealScene]:
  root = Path(root or DATA_ROOT)
  scenes: list[RealScene] = []
  search_roots = [
    root / "comma2k19_sample",
    root / "comma2k19_chunks",
  ]
  for sr in search_roots:
    if not sr.exists():
      continue
    for pos in sorted(sr.rglob("global_pose/frame_positions")):
      sc = load_comma2k19_segment(pos.parent.parent)
      if sc is not None:
        scenes.append(sc)
      if len(scenes) >= limit:
        return scenes
  return scenes


def load_tesla_segment(seg_dir: Path) -> RealScene | None:
  rlog = seg_dir / "rlog.zst"
  if not rlog.exists():
    rlog = seg_dir / "rlog"
  if not rlog.exists():
    return None
  try:
    import sys
    repo = Path(__file__).resolve().parents[4]
    if str(repo) not in sys.path:
      sys.path.insert(0, str(repo))
    from openpilot.tools.lib.logreader import LogReader
  except Exception:
    return None
  gps_t, lat, lon, alt, spd = [], [], [], [], []
  car_t, car_v, car_steer = [], [], []
  t0 = None
  for msg in LogReader(str(rlog)):
    ts = msg.logMonoTime * 1e-9
    if t0 is None:
      t0 = ts
    t = ts - t0
    which = msg.which()
    if which == "gpsLocationExternal":
      g = msg.gpsLocationExternal
      if abs(g.latitude) > 0.1:
        gps_t.append(t)
        lat.append(g.latitude)
        lon.append(g.longitude)
        alt.append(g.altitude)
        spd.append(g.speed)
    elif which == "carState":
      car_t.append(t)
      car_v.append(float(msg.carState.vEgo))
      car_steer.append(float(msg.carState.steeringAngleDeg))
  if len(gps_t) < 8:
    return None
  enu = latlon_to_enu(np.array(lat), np.array(lon), np.array(alt))
  xy = enu[:, :2]
  t = np.array(gps_t, dtype=np.float64)
  v = np.array(spd, dtype=np.float64)
  if float(np.median(v)) < 1.0 and car_v:
    v = np.interp(t, np.array(car_t), np.array(car_v))
  yaw = np.zeros(len(xy))
  if len(xy) >= 2:
    yaw[:-1] = np.arctan2(np.diff(xy[:, 1]), np.diff(xy[:, 0]))
    yaw[-1] = yaw[-2]
  video = seg_dir / "fcamera.hevc"
  return scene_from_ego(
    scene_id=f"tesla_replay_{seg_dir.name}",
    source="tesla_process_replay",
    t=t, xy=xy, yaw=yaw, v=v, agents=[],
    video_path=video if video.exists() else None,
    tags=["tesla", "model_y", "process_replay"],
  )


def discover_tesla(root: Path | None = None) -> list[RealScene]:
  root = Path(root or DATA_ROOT) / "tesla_replay"
  if not root.exists():
    return []
  scenes = []
  for d in sorted(p for p in root.iterdir() if p.is_dir()):
    sc = load_tesla_segment(d)
    if sc is not None:
      scenes.append(sc)
  return scenes


def discover_commavq(root: Path | None = None) -> dict:
  root = Path(root or DATA_ROOT) / "commavq"
  npy = list(root.rglob("*.npy")) if root.exists() else []
  return {"source": "commavq", "segments": len(npy), "note": "VQ tokens only; no metric pose for closed-loop driving"}
