"""PandaSet loader (poses + cuboid tracks)."""
from __future__ import annotations

import gzip
import json
import pickle
from pathlib import Path

import numpy as np

from tools.heliora_sim.realworld.loaders.common import DATA_ROOT, make_track, scene_from_ego, yaw_from_quat_wxyz
from tools.heliora_sim.realworld.scene import RealScene


def _load_pkl_gz(path: Path):
  with gzip.open(path, "rb") as f:
    return pickle.load(f)


def load_pandaset_seq(seq_dir: Path) -> RealScene | None:
  poses_path = seq_dir / "lidar" / "poses.json"
  if not poses_path.exists():
    poses_path = seq_dir / "meta" / "poses.json"
  if not poses_path.exists():
    return None
  poses = json.loads(poses_path.read_text())
  if not isinstance(poses, list) or len(poses) < 8:
    return None
  t = np.arange(len(poses), dtype=np.float64) * 0.1
  xy = []
  yaw = []
  for p in poses:
    pos = p.get("position", p)
    xy.append([pos.get("x", 0.0), pos.get("y", 0.0)])
    h = p.get("heading", {})
    if isinstance(h, dict) and {"w", "x", "y", "z"} <= set(h):
      yaw.append(yaw_from_quat_wxyz(h["w"], h["x"], h["y"], h["z"]))
    else:
      yaw.append(0.0)
  xy = np.asarray(xy, dtype=np.float64)
  origin = xy[0].copy()
  agents = []
  cuboid_dir = seq_dir / "annotations" / "cuboids"
  if cuboid_dir.exists():
    hist: dict[str, dict] = {}
    for i, fp in enumerate(sorted(cuboid_dir.glob("*.pkl.gz"))):
      try:
        df = _load_pkl_gz(fp)
      except Exception:
        continue
      if not hasattr(df, "iterrows"):
        continue
      for _, row in df.iterrows():
        uid = str(row.get("uuid", row.get("label", i)))
        label = str(row.get("label", "Car")).lower()
        kind = "pedestrian" if "pedestrian" in label else ("cyclist" if "bicycle" in label or "motorcycle" in label else "car")
        h = hist.setdefault(uid, {"t": [], "x": [], "y": [], "yaw": [], "kind": kind})
        pos = row.get("position")
        if isinstance(pos, dict):
          h["x"].append(float(pos.get("x", 0.0)) - origin[0])
          h["y"].append(float(pos.get("y", 0.0)) - origin[1])
        else:
          continue
        h["t"].append(i * 0.1)
        h["yaw"].append(float(row.get("yaw", 0.0)))
    for uid, h in hist.items():
      if len(h["t"]) < 3:
        continue
      agents.append(make_track(uid[:12], np.array(h["t"]), np.array(h["x"]), np.array(h["y"]), np.array(h["yaw"]), kind=h["kind"]))
      if len(agents) >= 24:
        break
  cam = seq_dir / "camera" / "front_camera"
  tags = ["pandaset"]
  if cam.exists():
    tags.append("camera")
  return scene_from_ego(
    scene_id=f"pandaset_{seq_dir.name}",
    source="pandaset",
    t=t, xy=xy - origin, yaw=np.asarray(yaw), v=np.zeros(len(t)),
    agents=agents, tags=tags,
  )


def discover_pandaset(root: Path | None = None, limit: int = 40) -> list[RealScene]:
  root = Path(root or DATA_ROOT) / "pandaset"
  if not root.exists():
    return []
  scenes = []
  seqs = [p for p in root.rglob("*") if p.is_dir() and ((p / "lidar").exists() or (p / "meta").exists())]
  for seq in sorted(seqs):
    sc = load_pandaset_seq(seq)
    if sc is not None:
      scenes.append(sc)
    if len(scenes) >= limit:
      break
  return scenes
