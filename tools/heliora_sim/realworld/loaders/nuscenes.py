"""nuScenes loader for official JSON tables, can_bus, map expansion, and HF mini pickles.

Ready for signed official archives. Also reads any extracted v1.0-mini / v1.0-trainval tree.
"""
from __future__ import annotations

import json
import pickle
from pathlib import Path

import numpy as np

from tools.heliora_sim.realworld.loaders.common import DATA_ROOT, make_track, scene_from_ego, yaw_from_quat_wxyz
from tools.heliora_sim.realworld.scene import RealScene


def _load_json(path: Path):
  return json.loads(path.read_text())


def _index(rows: list[dict], key: str = "token") -> dict:
  return {r[key]: r for r in rows}


def find_nuscenes_roots(root: Path | None = None) -> list[Path]:
  root = Path(root or DATA_ROOT) / "nuscenes"
  found: list[Path] = []
  if not root.exists():
    return found
  for sample_json in root.rglob("sample.json"):
    p = sample_json.parent
    if (p / "ego_pose.json").exists():
      found.append(p)
  return found


def load_nuscenes_tables(table_root: Path, max_scenes: int = 40) -> list[RealScene]:
  sample = _index(_load_json(table_root / "sample.json"))
  anns = _load_json(table_root / "sample_annotation.json") if (table_root / "sample_annotation.json").exists() else []
  poses = _index(_load_json(table_root / "ego_pose.json"))
  sample_data = _load_json(table_root / "sample_data.json") if (table_root / "sample_data.json").exists() else []
  scenes_meta = _load_json(table_root / "scene.json") if (table_root / "scene.json").exists() else []
  instances = _index(_load_json(table_root / "instance.json")) if (table_root / "instance.json").exists() else {}
  categories = _index(_load_json(table_root / "category.json")) if (table_root / "category.json").exists() else {}

  lidar_by_sample: dict[str, dict] = {}
  for sd in sample_data:
    if sd.get("is_key_frame") and "LIDAR_TOP" in str(sd.get("filename", "")):
      lidar_by_sample[sd["sample_token"]] = sd

  anns_by_sample: dict[str, list] = {}
  for a in anns:
    anns_by_sample.setdefault(a["sample_token"], []).append(a)

  out: list[RealScene] = []
  stride = max(1, len(scenes_meta) // max(1, max_scenes))
  for meta in scenes_meta[::stride][:max_scenes]:
    token = meta["first_sample_token"]
    ego_t, ego_xy, ego_yaw, ego_v = [], [], [], []
    agent_hist: dict[str, dict] = {}
    t = 0.0
    last_xy = None
    while token:
      smp = sample.get(token)
      if smp is None:
        break
      sd = lidar_by_sample.get(token)
      pose = poses.get(sd["ego_pose_token"]) if sd else None
      if pose is not None:
        xy = np.array(pose["translation"][:2], dtype=np.float64)
        q = pose["rotation"]
        yaw = yaw_from_quat_wxyz(q[0], q[1], q[2], q[3])
        if last_xy is None:
          v = 0.0
        else:
          v = float(np.linalg.norm(xy - last_xy) / 0.5)
        ego_t.append(t)
        ego_xy.append(xy)
        ego_yaw.append(yaw)
        ego_v.append(v)
        last_xy = xy
        for ann in anns_by_sample.get(token, []):
          inst = instances.get(ann["instance_token"], {})
          cat = categories.get(inst.get("category_token", ""), {}).get("name", "")
          kind = "pedestrian" if "pedestrian" in cat else ("cyclist" if "bicycle" in cat or "motorcycle" in cat else "car")
          if not any(k in cat for k in ("vehicle", "human", "cycle", "bicycle", "motorcycle", "bus", "truck", "car")):
            if kind == "car" and "vehicle" not in cat:
              continue
          hist = agent_hist.setdefault(ann["instance_token"], {"t": [], "x": [], "y": [], "yaw": [], "kind": kind,
                                                              "size": ann.get("size", [1.9, 4.6, 1.6])})
          hist["t"].append(t)
          hist["x"].append(float(ann["translation"][0]))
          hist["y"].append(float(ann["translation"][1]))
          q = ann.get("rotation", [1, 0, 0, 0])
          hist["yaw"].append(yaw_from_quat_wxyz(q[0], q[1], q[2], q[3]))
      token = smp.get("next") or ""
      t += 0.5
    if len(ego_t) < 8:
      continue
    origin = np.array(ego_xy[0], dtype=np.float64)
    xy = np.asarray(ego_xy) - origin
    agents = []
    for iid, hist in agent_hist.items():
      size = hist["size"]
      agents.append(make_track(
        iid[:12], np.array(hist["t"]), np.array(hist["x"]) - origin[0], np.array(hist["y"]) - origin[1],
        np.array(hist["yaw"]), kind=hist["kind"],
        width_m=float(size[0]), length_m=float(size[1]),
      ))
      if len(agents) >= 24:
        break
    sc = scene_from_ego(
      scene_id=f"nuscenes_{meta.get('name', meta.get('token', 'scene'))}",
      source="nuscenes",
      t=np.array(ego_t), xy=xy, yaw=np.array(ego_yaw), v=np.array(ego_v),
      agents=agents, tags=["nuscenes", meta.get("description", "")[:40]],
      notes=str(meta.get("description", "")),
    )
    if sc is not None:
      out.append(sc)
  return out


def load_can_bus_poses(can_bus_dir: Path, max_scenes: int = 20) -> list[RealScene]:
  """Build ego-only scenes from nuScenes CAN bus pose JSON when boxes are absent."""
  pose_files = sorted(can_bus_dir.rglob("*_pose.json"))
  out: list[RealScene] = []
  for pf in pose_files[:max_scenes]:
    try:
      rows = json.loads(pf.read_text())
    except Exception:
      continue
    if not isinstance(rows, list) or len(rows) < 16:
      continue
    t = np.array([r.get("utime", i) for i, r in enumerate(rows)], dtype=np.float64)
    t = (t - t[0]) * (1e-6 if t[-1] > 1e5 else 1.0)
    xy = np.array([r.get("pos", [0, 0, 0])[:2] for r in rows], dtype=np.float64)
    yaw = []
    for r in rows:
      q = r.get("orientation", [1, 0, 0, 0])
      yaw.append(yaw_from_quat_wxyz(q[0], q[1], q[2], q[3]))
    v = np.array([float(np.linalg.norm(r.get("vel", [0, 0, 0])[:2])) for r in rows], dtype=np.float64)
    origin = xy[0].copy()
    sc = scene_from_ego(
      scene_id=f"nuscenes_can_{pf.stem}",
      source="nuscenes_can_bus",
      t=t, xy=xy - origin, yaw=np.array(yaw), v=v, agents=[],
      tags=["nuscenes", "can_bus"],
    )
    if sc is not None:
      out.append(sc)
  return out


def load_mini_pickle(path: Path, max_scenes: int = 20) -> list[RealScene]:
  try:
    data = pickle.loads(path.read_bytes())
  except Exception:
    return []
  # Best-effort: accept a list of dicts with ego xy.
  scenes: list[RealScene] = []
  items = data if isinstance(data, list) else data.get("infos", data.get("data", [])) if isinstance(data, dict) else []
  if not isinstance(items, list):
    return []
  # Group by scene token if present.
  groups: dict[str, list] = {}
  for i, item in enumerate(items):
    if not isinstance(item, dict):
      continue
    key = str(item.get("scene_token") or item.get("scene_name") or item.get("token") or i // 40)
    groups.setdefault(key, []).append(item)
  for key, frames in list(groups.items())[:max_scenes]:
    xy = []
    yaw = []
    t = []
    for i, fr in enumerate(frames):
      trans = fr.get("ego2global_translation") or fr.get("translation") or fr.get("ego_translation")
      rot = fr.get("ego2global_rotation") or fr.get("rotation")
      if trans is None:
        continue
      xy.append(trans[:2])
      if rot is not None and len(rot) >= 4:
        yaw.append(yaw_from_quat_wxyz(rot[0], rot[1], rot[2], rot[3]))
      else:
        yaw.append(0.0)
      t.append(i * 0.5)
    if len(xy) < 8:
      continue
    xy = np.asarray(xy, dtype=np.float64)
    origin = xy[0].copy()
    sc = scene_from_ego(
      scene_id=f"nuscenes_pkl_{key[:16]}",
      source="nuscenes_hf_mini",
      t=np.asarray(t), xy=xy - origin, yaw=np.asarray(yaw),
      v=np.zeros(len(t)), agents=[], tags=["nuscenes", "hf_mini"],
    )
    if sc is not None:
      scenes.append(sc)
  return scenes


def discover_nuscenes(root: Path | None = None) -> list[RealScene]:
  root = Path(root or DATA_ROOT)
  scenes: list[RealScene] = []
  for table_root in find_nuscenes_roots(root):
    scenes.extend(load_nuscenes_tables(table_root))
  can_dir = root / "nuscenes"
  if can_dir.exists() and not scenes:
    scenes.extend(load_can_bus_poses(can_dir))
    for pkl in can_dir.glob("*mini*.pickle"):
      scenes.extend(load_mini_pickle(pkl))
  return scenes
