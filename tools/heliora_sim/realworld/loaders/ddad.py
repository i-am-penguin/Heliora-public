"""DDAD / TRI public loader. Full DDAD.tar is ~275 GB; tiny subset is used locally."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from tools.heliora_sim.realworld.loaders.common import DATA_ROOT, make_track, scene_from_ego
from tools.heliora_sim.realworld.scene import RealScene


def _pose_xy_yaw(pose) -> tuple[float, float, float] | None:
  if pose is None:
    return None
  if isinstance(pose, dict):
    if "translation" in pose:
      t = pose["translation"]
      yaw = 0.0
      rot = pose.get("rotation")
      if isinstance(rot, dict) and "w" in rot:
        from tools.heliora_sim.realworld.loaders.common import yaw_from_quat_wxyz
        yaw = yaw_from_quat_wxyz(rot["w"], rot.get("x", 0), rot.get("y", 0), rot.get("z", 0))
      return float(t[0] if isinstance(t, (list, tuple)) else t.get("x", 0.0)), float(t[1] if isinstance(t, (list, tuple)) else t.get("y", 0.0)), yaw
    if "x" in pose and "y" in pose:
      return float(pose["x"]), float(pose["y"]), float(pose.get("yaw", 0.0))
  if isinstance(pose, (list, tuple)) and len(pose) >= 2:
    return float(pose[0]), float(pose[1]), 0.0
  return None


def load_ddad_scene_json(path: Path) -> RealScene | None:
  try:
    data = json.loads(path.read_text())
  except Exception:
    return None
  frames = data.get("data", data.get("frames", data if isinstance(data, list) else []))
  if not isinstance(frames, list) or len(frames) < 8:
    return None
  t, xy, yaw = [], [], []
  for i, fr in enumerate(frames):
    pose = None
    if isinstance(fr, dict):
      pose = fr.get("pose") or fr.get("ego_pose") or (fr.get("datum") or {}).get("pose")
      if pose is None and "lidar" in fr:
        pose = fr["lidar"].get("pose")
    parsed = _pose_xy_yaw(pose)
    if parsed is None:
      continue
    t.append(i * 0.1)
    xy.append([parsed[0], parsed[1]])
    yaw.append(parsed[2])
  if len(t) < 8:
    return None
  xy = np.asarray(xy, dtype=np.float64)
  origin = xy[0].copy()
  return scene_from_ego(
    scene_id=f"ddad_{path.stem}",
    source="ddad",
    t=np.asarray(t), xy=xy - origin, yaw=np.asarray(yaw), v=np.zeros(len(t)),
    agents=[], tags=["ddad"],
  )


def discover_ddad(root: Path | None = None, limit: int = 20) -> list[RealScene]:
  root = Path(root or DATA_ROOT) / "ddad"
  if not root.exists():
    return []
  scenes = []
  for js in sorted(root.rglob("*.json")):
    sc = load_ddad_scene_json(js)
    if sc is not None:
      scenes.append(sc)
    if len(scenes) >= limit:
      break
  return scenes
