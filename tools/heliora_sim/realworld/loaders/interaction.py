"""INTERACTION dataset loader (roundabouts, intersections, merges)."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from tools.heliora_sim.realworld.loaders.common import DATA_ROOT, make_track, scene_from_ego
from tools.heliora_sim.realworld.scene import RealScene


def load_track_csv(path: Path, max_cases: int = 8) -> list[RealScene]:
  import pandas as pd
  try:
    df = pd.read_csv(path)
  except Exception:
    try:
      df = pd.read_csv(path, encoding="latin-1")
    except Exception:
      return []
  cols = {c.lower(): c for c in df.columns}
  def col(*names):
    for n in names:
      if n in cols:
        return cols[n]
    return None
  tid = col("track_id")
  ts = col("timestamp_ms", "timestamp")
  x = col("x")
  y = col("y")
  if not all([tid, ts, x, y]):
    return []
  case_col = col("case_id")
  scenes: list[RealScene] = []
  groups = df.groupby(case_col) if case_col else [(path.stem, df)]
  for i, (case, g) in enumerate(groups):
    if i >= max_cases:
      break
    # Ego = longest vehicle track.
    best = None
    best_n = 0
    for track_id, tg in g.groupby(tid):
      if len(tg) > best_n:
        best_n = len(tg)
        best = (track_id, tg)
    if best is None or best_n < 12:
      continue
    ego_id, ego = best
    ego = ego.sort_values(ts)
    t = ego[ts].to_numpy(dtype=np.float64)
    t = (t - t[0]) * (0.001 if t[-1] > 100 else 1.0)
    xy = ego[[x, y]].to_numpy(dtype=np.float64)
    origin = xy[0].copy()
    xy = xy - origin
    yaw_col = col("psi_rad", "psi", "heading")
    yaw = ego[yaw_col].to_numpy(dtype=np.float64) if yaw_col else np.zeros(len(ego))
    vx = col("vx")
    vy = col("vy")
    if vx and vy:
      v = np.hypot(ego[vx].to_numpy(dtype=np.float64), ego[vy].to_numpy(dtype=np.float64))
    else:
      v = np.zeros(len(ego))
    agents = []
    for track_id, tg in g.groupby(tid):
      if track_id == ego_id:
        continue
      tg = tg.sort_values(ts)
      at = tg[ts].to_numpy(dtype=np.float64)
      at = (at - ego[ts].iloc[0]) * (0.001 if ego[ts].iloc[-1] > 100 else 1.0)
      kind = "car"
      ac = col("agent_type")
      if ac:
        kind_s = str(tg[ac].iloc[0]).lower()
        kind = "pedestrian" if "ped" in kind_s else ("cyclist" if "bicycle" in kind_s else "car")
      agents.append(make_track(
        str(track_id), at, tg[x].to_numpy() - origin[0], tg[y].to_numpy() - origin[1],
        tg[yaw_col].to_numpy() if yaw_col else None,
        np.hypot(tg[vx], tg[vy]) if vx and vy else None,
        kind=kind,
      ))
      if len(agents) >= 24:
        break
    tags = ["interaction"]
    name = path.stem.lower()
    if "round" in name:
      tags.append("roundabout")
    sc = scene_from_ego(
      scene_id=f"interaction_{path.stem}_{case}",
      source="interaction",
      t=t, xy=xy, yaw=yaw, v=v, agents=agents, tags=tags,
    )
    if sc is not None:
      scenes.append(sc)
  return scenes


def discover_interaction(root: Path | None = None, limit: int = 60) -> list[RealScene]:
  root = Path(root or DATA_ROOT) / "interaction"
  if not root.exists():
    return []
  scenes: list[RealScene] = []
  csvs = sorted(root.rglob("*vehicle_tracks*.csv")) + sorted(root.rglob("*.csv"))
  seen = set()
  for csv in csvs:
    if csv in seen:
      continue
    seen.add(csv)
    scenes.extend(load_track_csv(csv, max_cases=6))
    if len(scenes) >= limit:
      break
  return scenes[:limit]
