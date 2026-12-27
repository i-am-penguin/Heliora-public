"""Argoverse 2 motion-forecasting and sensor-log loaders."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from tools.heliora_sim.realworld.loaders.common import DATA_ROOT, make_track, scene_from_ego, speeds_from_xy
from tools.heliora_sim.realworld.scene import RealScene

KIND = {
  "vehicle": "car",
  "bus": "car",
  "pedestrian": "pedestrian",
  "cyclist": "cyclist",
  "motorcyclist": "cyclist",
}


def _read_table(path: Path):
  import pandas as pd
  if path.suffix == ".parquet":
    return pd.read_parquet(path)
  if path.suffix == ".feather":
    return pd.read_feather(path)
  raise ValueError(path)


def load_motion_scenario(scene_dir: Path) -> RealScene | None:
  parquets = list(scene_dir.glob("scenario_*.parquet"))
  if not parquets:
    return None
  df = _read_table(parquets[0])
  if df.empty:
    return None
  track_ids = df["track_id"].astype(str)
  ego_id = "AV" if (track_ids == "AV").any() else str(df["focal_track_id"].iloc[0])
  ego = df[track_ids == ego_id].sort_values("timestep")
  if ego.empty:
    return None
  t = ego["timestep"].to_numpy(dtype=np.float64) * 0.1
  xy = ego[["position_x", "position_y"]].to_numpy(dtype=np.float64)
  yaw = ego["heading"].to_numpy(dtype=np.float64)
  v = np.hypot(ego["velocity_x"].to_numpy(dtype=np.float64), ego["velocity_y"].to_numpy(dtype=np.float64))
  agents = []
  for tid, g in df.groupby(df["track_id"].astype(str)):
    if tid == ego_id:
      continue
    g = g.sort_values("timestep")
    kind = KIND.get(str(g["object_type"].iloc[0]), "car")
    if kind == "car" and str(g["object_type"].iloc[0]) in ("static", "background"):
      continue
    agents.append(make_track(
      tid,
      g["timestep"].to_numpy(dtype=np.float64) * 0.1,
      g["position_x"].to_numpy(dtype=np.float64),
      g["position_y"].to_numpy(dtype=np.float64),
      g["heading"].to_numpy(dtype=np.float64),
      np.hypot(g["velocity_x"].to_numpy(dtype=np.float64), g["velocity_y"].to_numpy(dtype=np.float64)),
      kind=kind,
      length_m=4.6 if kind == "car" else (0.8 if kind == "pedestrian" else 1.8),
      width_m=1.9 if kind == "car" else 0.7,
    ))
    if len(agents) >= 24:
      break
  city = str(df["city"].iloc[0]) if "city" in df.columns else ""
  return scene_from_ego(
    scene_id=f"av2_{scene_dir.name}",
    source="argoverse2_motion",
    t=t, xy=xy, yaw=yaw, v=v, agents=agents,
    tags=["argoverse2", city],
    notes=f"AV2 motion {city}",
  )


def load_sensor_log(log_dir: Path) -> RealScene | None:
  pose_path = log_dir / "city_SE3_egovehicle.feather"
  if not pose_path.exists():
    return None
  pose = _read_table(pose_path).sort_values("timestamp_ns")
  t = (pose["timestamp_ns"].to_numpy(dtype=np.float64) - float(pose["timestamp_ns"].iloc[0])) * 1e-9
  xy = pose[["tx_m", "ty_m"]].to_numpy(dtype=np.float64)
  qw = pose["qw"].to_numpy(dtype=np.float64)
  qx = pose["qx"].to_numpy(dtype=np.float64)
  qy = pose["qy"].to_numpy(dtype=np.float64)
  qz = pose["qz"].to_numpy(dtype=np.float64)
  yaw = np.arctan2(2.0 * (qw * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz))
  v = speeds_from_xy(t, xy)
  agents = []
  ann_path = log_dir / "annotations.feather"
  if ann_path.exists():
    ann = _read_table(ann_path)
    cols = set(ann.columns)
    id_col = "track_uuid" if "track_uuid" in cols else ("track_id" if "track_id" in cols else None)
    if id_col and {"tx_m", "ty_m", "timestamp_ns"}.issubset(cols):
      t0 = float(pose["timestamp_ns"].iloc[0])
      for i, (tid, g) in enumerate(ann.groupby(id_col)):
        g = g.sort_values("timestamp_ns")
        cat = str(g["category"].iloc[0]).lower() if "category" in g.columns else "vehicle"
        kind = "pedestrian" if "pedestrian" in cat else ("cyclist" if "cyclist" in cat or "bicycle" in cat else "car")
        agents.append(make_track(
          str(tid),
          (g["timestamp_ns"].to_numpy(dtype=np.float64) - t0) * 1e-9,
          g["tx_m"].to_numpy(dtype=np.float64),
          g["ty_m"].to_numpy(dtype=np.float64),
          kind=kind,
        ))
        if i >= 23:
          break
  cam_dir = log_dir / "sensors" / "cameras" / "ring_front_center"
  video = None
  tags = ["argoverse2", "sensor"]
  if cam_dir.exists():
    tags.append("camera")
  return scene_from_ego(
    scene_id=f"av2s_{log_dir.name}",
    source="argoverse2_sensor",
    t=t, xy=xy, yaw=yaw, v=v, agents=agents,
    video_path=video,
    tags=tags,
  )


def discover_av2(root: Path | None = None, limit: int = 240) -> list[RealScene]:
  root = Path(root or DATA_ROOT)
  scenes: list[RealScene] = []
  val = root / "argoverse2" / "val"
  if val.exists():
    for d in sorted(p for p in val.iterdir() if p.is_dir()):
      sc = load_motion_scenario(d)
      if sc is not None:
        scenes.append(sc)
      if len(scenes) >= limit:
        break
  sensor = root / "argoverse2" / "sensor"
  if sensor.exists():
    for d in sorted(p for p in sensor.iterdir() if p.is_dir()):
      sc = load_sensor_log(d)
      if sc is not None:
        scenes.append(sc)
  return scenes
