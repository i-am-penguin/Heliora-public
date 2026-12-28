"""Discover RealScene objects from every local public driving dataset."""
from __future__ import annotations

from collections import Counter
from pathlib import Path

from tools.heliora_sim.realworld.loaders import (
  discover_av2,
  discover_comma2k19,
  discover_commavq,
  discover_ddad,
  discover_interaction,
  discover_nuplan,
  discover_nuscenes,
  discover_once,
  discover_pandaset,
  discover_tesla,
  discover_waymo,
  mirror_status,
)
from tools.heliora_sim.realworld.loaders.common import DATA_ROOT
from tools.heliora_sim.realworld.scene import RealScene


def discover_all(root: Path | None = None, av2_limit: int = 240, nuplan_db_limit: int = 48) -> list[RealScene]:
  root = Path(root or DATA_ROOT)
  scenes: list[RealScene] = []
  loaders = [
    lambda: discover_tesla(root),
    lambda: discover_comma2k19(root, limit=40),
    lambda: discover_nuplan(root, limit_db=nuplan_db_limit, windows_per_db=1),
    lambda: discover_av2(root, limit=av2_limit),
    lambda: discover_waymo(root),
    lambda: discover_nuscenes(root),
    lambda: discover_interaction(root),
    lambda: discover_pandaset(root),
    lambda: discover_ddad(root),
    lambda: discover_once(root),
  ]
  for fn in loaders:
    try:
      loaded = fn()
      print(f"[catalog] loaded {len(loaded)} scenes", flush=True)
      scenes.extend(loaded)
    except Exception as exc:
      print(f"[catalog] loader failed: {exc}", flush=True)
  return scenes


def split_scenes(scenes: list[RealScene], split: str) -> list[RealScene]:
  """Dev scenes are for tuning. Validation scenes stay unused by fixes."""
  if split in ("all", "", None):
    return scenes
  out = []
  for scene in scenes:
    bucket = sum(scene.scene_id.encode("utf-8")) % 5
    is_val = bucket == 0
    if split == "validation" and is_val:
      out.append(scene)
    elif split == "dev" and not is_val:
      out.append(scene)
  return out


def inventory(root: Path | None = None, parse_scenes: bool = False) -> dict:
  root = Path(root or DATA_ROOT)
  files = {
    "tesla_process_replay": len(list((root / "tesla_replay").glob("*/rlog.zst"))) if (root / "tesla_replay").exists() else 0,
    "comma2k19": len(list(root.glob("comma2k19*/**/global_pose/frame_positions"))),
    "nuplan_db": len(list((root / "nuplan").rglob("*.db"))) if (root / "nuplan").exists() else 0,
    "argoverse2_motion": len(list((root / "argoverse2" / "val").glob("*/scenario_*.parquet"))) if (root / "argoverse2" / "val").exists() else 0,
    "argoverse2_sensor": len(list((root / "argoverse2" / "sensor").glob("*/city_SE3_egovehicle.feather"))) if (root / "argoverse2" / "sensor").exists() else 0,
    "waymo_motion_tfrecord": len([p for p in (root / "waymo").rglob("*.tfrecord*") if not p.name.startswith("segment-")]) if (root / "waymo").exists() else 0,
    "waymo_perception_tfrecord": len(list((root / "waymo").rglob("segment-*.tfrecord*"))) if (root / "waymo").exists() else 0,
    "nuscenes_tables": len(list((root / "nuscenes").rglob("sample.json"))) if (root / "nuscenes").exists() else 0,
    "interaction_csv": len(list((root / "interaction").rglob("*.csv"))) if (root / "interaction").exists() else 0,
    "pandaset_seq": len(list((root / "pandaset").rglob("lidar/poses.json"))) if (root / "pandaset").exists() else 0,
    "ddad_json": len(list((root / "ddad").rglob("*.json"))) if (root / "ddad").exists() else 0,
    "once_json": len(list((root / "once").rglob("*.json"))) if (root / "once").exists() else 0,
  }
  out = {
    "data_root": str(root),
    "files": files,
    "commavq": discover_commavq(root),
    "mirrors": mirror_status(root),
  }
  if parse_scenes:
    scenes = discover_all(root)
    counts = Counter(s.source for s in scenes)
    out["n_scenes"] = len(scenes)
    out["by_source"] = dict(counts)
    out["scene_ids"] = [s.scene_id for s in scenes[:40]]
  return out
