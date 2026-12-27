"""ONCE dataset loader. Official archives are public via Google Drive / Baidu."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from tools.heliora_sim.realworld.loaders.common import DATA_ROOT, make_track, scene_from_ego
from tools.heliora_sim.realworld.scene import RealScene


def load_once_sequence(seq_dir: Path) -> RealScene | None:
  js = seq_dir / f"{seq_dir.name}.json"
  if not js.exists():
    cands = list(seq_dir.glob("*.json"))
    if not cands:
      return None
    js = cands[0]
  try:
    data = json.loads(js.read_text())
  except Exception:
    return None
  frames = data.get("frames", data if isinstance(data, list) else [])
  if not isinstance(frames, list) or len(frames) < 8:
    return None
  t, xy, yaw = [], [], []
  agent_hist: dict[str, dict] = {}
  for i, fr in enumerate(frames):
    pose = fr.get("pose")
    if pose is None:
      continue
    mat = np.asarray(pose, dtype=np.float64)
    if mat.size == 16:
      mat = mat.reshape(4, 4)
      x, y = float(mat[0, 3]), float(mat[1, 3])
      yaw_i = float(np.arctan2(mat[1, 0], mat[0, 0]))
    elif mat.size >= 3:
      x, y = float(mat[0]), float(mat[1])
      yaw_i = float(mat[2]) if mat.size > 2 else 0.0
    else:
      continue
    t.append(i * 0.5)
    xy.append([x, y])
    yaw.append(yaw_i)
    for j, box in enumerate(fr.get("annos", {}).get("boxes_3d", []) if isinstance(fr.get("annos"), dict) else []):
      names = fr.get("annos", {}).get("names", [])
      name = str(names[j]).lower() if j < len(names) else "car"
      kind = "pedestrian" if "ped" in name else ("cyclist" if "cycl" in name or "bike" in name else "car")
      # boxes in lidar frame: x,y,z,l,w,h,yaw — lift with ego pose approximately
      bx, by = float(box[0]), float(box[1])
      gx = x + np.cos(yaw_i) * bx - np.sin(yaw_i) * by
      gy = y + np.sin(yaw_i) * bx + np.cos(yaw_i) * by
      key = f"{name}_{j}"
      hist = agent_hist.setdefault(key, {"t": [], "x": [], "y": [], "kind": kind})
      hist["t"].append(i * 0.5)
      hist["x"].append(gx)
      hist["y"].append(gy)
  if len(t) < 8:
    return None
  xy = np.asarray(xy, dtype=np.float64)
  origin = xy[0].copy()
  agents = []
  for key, h in agent_hist.items():
    if len(h["t"]) < 3:
      continue
    agents.append(make_track(key, np.array(h["t"]), np.array(h["x"]) - origin[0], np.array(h["y"]) - origin[1], kind=h["kind"]))
    if len(agents) >= 24:
      break
  return scene_from_ego(
    scene_id=f"once_{seq_dir.name}",
    source="once",
    t=np.asarray(t), xy=xy - origin, yaw=np.asarray(yaw), v=np.zeros(len(t)),
    agents=agents, tags=["once"],
  )


def discover_once(root: Path | None = None, limit: int = 20) -> list[RealScene]:
  root = Path(root or DATA_ROOT) / "once"
  if not root.exists():
    return []
  scenes = []
  for seq in sorted(p for p in root.rglob("*") if p.is_dir()):
    sc = load_once_sequence(seq)
    if sc is not None:
      scenes.append(sc)
    if len(scenes) >= limit:
      break
  return scenes
