"""nuPlan SQLite log loader for mini and full train/val/test DBs."""
from __future__ import annotations

import sqlite3
from pathlib import Path

import numpy as np

from tools.heliora_sim.realworld.loaders.common import DATA_ROOT, make_track, scene_from_ego, yaw_from_quat_wxyz
from tools.heliora_sim.realworld.scene import RealScene

KIND = {
  "vehicle": "car",
  "bicycle": "cyclist",
  "pedestrian": "pedestrian",
}


def _connect(db_path: Path) -> sqlite3.Connection:
  con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
  con.row_factory = sqlite3.Row
  return con


def load_nuplan_db(db_path: Path, window_s: float = 20.0, max_scenes: int = 3) -> list[RealScene]:
  scenes: list[RealScene] = []
  try:
    con = _connect(db_path)
  except sqlite3.Error:
    return scenes
  try:
    ego_rows = con.execute(
      "SELECT timestamp, x, y, qw, qx, qy, qz, vx, vy FROM ego_pose ORDER BY timestamp"
    ).fetchall()
    if len(ego_rows) < 20:
      return scenes
    # Keep ~10 Hz so closed-loop scenes stay cheap to build.
    ego_rows = ego_rows[::2]
    tags = [r[0] for r in con.execute("SELECT DISTINCT type FROM scenario_tag LIMIT 12").fetchall()]
    log = con.execute("SELECT location, logfile FROM log LIMIT 1").fetchone()
    location = str(log["location"]) if log else ""
    # Sample windows where ego is moving.
    t0 = int(ego_rows[0]["timestamp"])
    t_end = int(ego_rows[-1]["timestamp"])
    step_us = int(window_s * 1e6)
    starts = list(range(t0, max(t0 + 1, t_end - step_us), step_us))
    picked = 0
    for start in starts:
      stop = start + step_us
      window = [r for r in ego_rows if start <= int(r["timestamp"]) <= stop]
      if len(window) < 12:
        continue
      t = np.array([(int(r["timestamp"]) - start) * 1e-6 for r in window], dtype=np.float64)
      xy = np.array([[r["x"], r["y"]] for r in window], dtype=np.float64)
      yaw = np.array([yaw_from_quat_wxyz(r["qw"], r["qx"], r["qy"], r["qz"]) for r in window], dtype=np.float64)
      v = np.hypot([r["vx"] for r in window], [r["vy"] for r in window]).astype(np.float64)
      if float(np.median(v)) < 2.0:
        continue
      origin = xy[0].copy()
      xy = xy - origin
      agents = _agents_in_window(con, start, stop, origin)
      sc = scene_from_ego(
        scene_id=f"nuplan_{db_path.stem}_{picked}",
        source="nuplan",
        t=t, xy=xy, yaw=yaw, v=v, agents=agents,
        tags=["nuplan", location] + tags[:6],
        notes=f"{location} {db_path.name}",
      )
      if sc is not None:
        scenes.append(sc)
        picked += 1
      if picked >= max_scenes:
        break
  finally:
    con.close()
  return scenes


def _agents_in_window(con: sqlite3.Connection, start: int, stop: int, origin: np.ndarray) -> list:
  rows = con.execute(
    """
    SELECT lp.timestamp, lb.track_token, lb.x, lb.y, lb.yaw, lb.vx, lb.vy,
           tr.length, tr.width, c.name
    FROM lidar_pc lp
    JOIN lidar_box lb ON lb.lidar_pc_token = lp.token
    JOIN track tr ON lb.track_token = tr.token
    JOIN category c ON tr.category_token = c.token
    WHERE lp.timestamp BETWEEN ? AND ?
      AND (lp.timestamp / 100000) % 5 = 0
    ORDER BY lb.track_token, lp.timestamp
    """,
    (start, stop),
  ).fetchall()
  grouped: dict[bytes, list] = {}
  for r in rows:
    grouped.setdefault(r["track_token"], []).append(r)
  agents = []
  for token, items in grouped.items():
    name = str(items[0]["name"])
    kind = KIND.get(name)
    if kind is None:
      continue
    if len(items) < 3:
      continue
    t = np.array([(int(r["timestamp"]) - start) * 1e-6 for r in items], dtype=np.float64)
    x = np.array([r["x"] for r in items], dtype=np.float64) - origin[0]
    y = np.array([r["y"] for r in items], dtype=np.float64) - origin[1]
    yaw = np.array([r["yaw"] for r in items], dtype=np.float64)
    v = np.hypot([r["vx"] for r in items], [r["vy"] for r in items]).astype(np.float64)
    agents.append(make_track(
      token.hex()[:12], t, x, y, yaw, v,
      length_m=float(items[0]["length"] or 4.6),
      width_m=float(items[0]["width"] or 1.9),
      kind=kind,
    ))
    if len(agents) >= 24:
      break
  return agents


def discover_nuplan(root: Path | None = None, limit_db: int = 64, windows_per_db: int = 2) -> list[RealScene]:
  root = Path(root or DATA_ROOT)
  db_paths = sorted((root / "nuplan").rglob("*.db"))
  scenes: list[RealScene] = []
  for db in db_paths[:limit_db]:
    scenes.extend(load_nuplan_db(db, max_scenes=windows_per_db))
  return scenes
