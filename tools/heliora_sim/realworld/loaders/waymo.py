"""Waymo Open Motion / Perception loaders.

Supports:
- official / HF tfrecord Scenario shards (pure-Python TFRecord + protobuf wire decode)
- Waymo v2 parquet perception tables (vehicle_pose, lidar_box)
- signed-link drops under $HELIORA_DATA_ROOT/waymo
"""
from __future__ import annotations

import struct
from pathlib import Path

import numpy as np

from tools.heliora_sim.realworld.loaders.common import DATA_ROOT, make_track, scene_from_ego
from tools.heliora_sim.realworld.scene import RealScene

KIND = {1: "car", 2: "pedestrian", 3: "cyclist"}


def _read_varint(buf: bytes, i: int) -> tuple[int, int]:
  shift = 0
  n = 0
  while True:
    b = buf[i]
    i += 1
    n |= (b & 0x7F) << shift
    if not (b & 0x80):
      return n, i
    shift += 7


def _parse_fields(buf: bytes, skip_fields: set[int] | None = None) -> dict[int, list]:
  i = 0
  out: dict[int, list] = {}
  n = len(buf)
  skip_fields = skip_fields or set()
  while i < n:
    key, i = _read_varint(buf, i)
    field, wire = key >> 3, key & 7
    if wire == 0:
      val, i = _read_varint(buf, i)
    elif wire == 1:
      val = buf[i:i + 8]
      i += 8
    elif wire == 2:
      ln, i = _read_varint(buf, i)
      if field in skip_fields:
        i += ln
        continue
      val = buf[i:i + ln]
      i += ln
    elif wire == 5:
      val = buf[i:i + 4]
      i += 4
    else:
      break
    out.setdefault(field, []).append((wire, val))
  return out


def _as_f64(wire: int, val) -> float:
  if wire == 1:
    return struct.unpack("<d", val)[0]
  if wire == 5:
    return float(struct.unpack("<f", val)[0])
  if wire == 0:
    return float(val)
  return 0.0


def _as_f32(wire: int, val) -> float:
  if wire == 5:
    return float(struct.unpack("<f", val)[0])
  return _as_f64(wire, val)


def iter_tfrecord(path: Path):
  with path.open("rb") as f:
    while True:
      hdr = f.read(12)
      if len(hdr) < 12:
        return
      (length,) = struct.unpack("<Q", hdr[:8])
      data = f.read(length)
      crc = f.read(4)
      if len(data) < length or len(crc) < 4:
        return
      yield data


def parse_scenario(buf: bytes) -> dict | None:
  fields = _parse_fields(buf)
  timestamps = []
  for w, v in fields.get(1, []):
    if w == 2 and isinstance(v, (bytes, bytearray)):
      for i in range(0, len(v), 8):
        if i + 8 <= len(v):
          timestamps.append(struct.unpack("<d", v[i:i + 8])[0])
    else:
      timestamps.append(_as_f64(w, v))
  tracks = []
  for w, raw in fields.get(2, []):
    if w != 2:
      continue
    tf = _parse_fields(raw)
    tid = tf.get(1, [(0, 0)])[0][1]
    otype = tf.get(2, [(0, 1)])[0][1]
    states = []
    for sw, sraw in tf.get(3, []):
      if sw != 2:
        continue
      sf = _parse_fields(sraw)
      valid = True
      if 11 in sf:
        valid = bool(sf[11][0][1])
      states.append({
        "x": _as_f64(*sf[2][0]) if 2 in sf else 0.0,
        "y": _as_f64(*sf[3][0]) if 3 in sf else 0.0,
        "length": _as_f32(*sf[5][0]) if 5 in sf else 4.6,
        "width": _as_f32(*sf[6][0]) if 6 in sf else 1.9,
        "heading": _as_f32(*sf[8][0]) if 8 in sf else 0.0,
        "vx": _as_f32(*sf[9][0]) if 9 in sf else 0.0,
        "vy": _as_f32(*sf[10][0]) if 10 in sf else 0.0,
        "valid": valid,
      })
    tracks.append({"id": int(tid), "type": int(otype), "states": states})
  sid = ""
  if 5 in fields and fields[5][0][0] == 2:
    sid = fields[5][0][1].decode("utf-8", "replace")
  sdc = int(fields.get(6, [(0, 0)])[0][1])
  if not tracks or not timestamps:
    return None
  return {"scenario_id": sid, "timestamps": timestamps, "tracks": tracks, "sdc": sdc}


def scenario_to_scene(parsed: dict, source: str = "waymo_motion") -> RealScene | None:
  tracks = parsed["tracks"]
  sdc = int(parsed["sdc"])
  if sdc < 0 or sdc >= len(tracks):
    sdc = 0
  ts = np.asarray(parsed["timestamps"], dtype=np.float64)
  ts = ts - ts[0]
  ego = tracks[sdc]
  xs, ys, yaw, vv, tt = [], [], [], [], []
  for i, st in enumerate(ego["states"]):
    if not st["valid"]:
      continue
    tt.append(ts[i] if i < len(ts) else i * 0.1)
    xs.append(st["x"])
    ys.append(st["y"])
    yaw.append(st["heading"])
    vv.append(math_hypot(st["vx"], st["vy"]))
  if len(tt) < 8:
    return None
  origin = np.array([xs[0], ys[0]], dtype=np.float64)
  agents = []
  for i, tr in enumerate(tracks):
    if i == sdc:
      continue
    kind = KIND.get(tr["type"])
    if kind is None:
      continue
    at, ax, ay, ayaw, av = [], [], [], [], []
    for j, st in enumerate(tr["states"]):
      if not st["valid"]:
        continue
      at.append(ts[j] if j < len(ts) else j * 0.1)
      ax.append(st["x"] - origin[0])
      ay.append(st["y"] - origin[1])
      ayaw.append(st["heading"])
      av.append(math_hypot(st["vx"], st["vy"]))
    if len(at) < 3:
      continue
    agents.append(make_track(
      str(tr["id"]), np.array(at), np.array(ax), np.array(ay), np.array(ayaw), np.array(av),
      length_m=float(tr["states"][0]["length"]), width_m=float(tr["states"][0]["width"]), kind=kind,
    ))
    if len(agents) >= 24:
      break
  return scene_from_ego(
    scene_id=f"waymo_{parsed.get('scenario_id') or 'scene'}",
    source=source,
    t=np.asarray(tt), xy=np.stack([np.asarray(xs) - origin[0], np.asarray(ys) - origin[1]], axis=1),
    yaw=np.asarray(yaw), v=np.asarray(vv), agents=agents, tags=["waymo", source],
  )


def math_hypot(a: float, b: float) -> float:
  return float(np.hypot(a, b))


def load_tfrecord_file(path: Path, max_scenes: int = 40) -> list[RealScene]:
  if path.name.startswith("segment-"):
    sc = load_perception_tfrecord(path)
    return [sc] if sc is not None else []
  scenes: list[RealScene] = []
  for raw in iter_tfrecord(path):
    parsed = parse_scenario(raw)
    if parsed is None:
      continue
    sc = scenario_to_scene(parsed)
    if sc is not None:
      scenes.append(sc)
    if len(scenes) >= max_scenes:
      break
  return scenes


def _pose_xy_yaw(transform_bytes: bytes) -> tuple[float, float, float] | None:
  tf = _parse_fields(transform_bytes)
  vals = []
  for wire, raw in tf.get(1, []):
    if wire == 1:
      vals.append(struct.unpack("<d", raw)[0])
    elif wire == 2:
      # packed repeated doubles
      for i in range(0, len(raw), 8):
        if i + 8 <= len(raw):
          vals.append(struct.unpack("<d", raw[i:i + 8])[0])
  if len(vals) < 8:
    return None
  x, y = float(vals[3]), float(vals[7])
  yaw = float(np.arctan2(vals[4], vals[0]))
  return x, y, yaw


def load_perception_tfrecord(path: Path) -> RealScene | None:
  ts, xs, ys, yaws = [], [], [], []
  agent_hist: dict[str, dict] = {}
  t0 = None
  for raw in iter_tfrecord(path):
    fields = _parse_fields(raw, skip_fields={4, 5, 7, 8, 9, 10})
    if 2 not in fields or 3 not in fields:
      continue
    t_us = int(fields[2][0][1])
    if t0 is None:
      t0 = t_us
    pose = _pose_xy_yaw(fields[3][0][1])
    if pose is None:
      continue
    x, y, yaw = pose
    t = (t_us - t0) * 1e-6
    ts.append(t)
    xs.append(x)
    ys.append(y)
    yaws.append(yaw)
    c, s = np.cos(yaw), np.sin(yaw)
    for wire, lab in fields.get(6, []):
      if wire != 2:
        continue
      lf = _parse_fields(lab)
      lid = lf[4][0][1].decode("utf-8", "replace") if 4 in lf and lf[4][0][0] == 2 else f"obj{len(agent_hist)}"
      ltype = int(lf[3][0][1]) if 3 in lf else 1
      kind = {1: "car", 2: "pedestrian", 4: "cyclist"}.get(ltype)
      if kind is None or 1 not in lf:
        continue
      box = _parse_fields(lf[1][0][1])
      bx = _as_f64(*box[1][0]) if 1 in box else 0.0
      by = _as_f64(*box[2][0]) if 2 in box else 0.0
      heading = _as_f64(*box[7][0]) if 7 in box else 0.0
      gx = x + c * bx - s * by
      gy = y + s * bx + c * by
      hist = agent_hist.setdefault(lid, {"t": [], "x": [], "y": [], "yaw": [], "kind": kind})
      hist["t"].append(t)
      hist["x"].append(gx)
      hist["y"].append(gy)
      hist["yaw"].append(yaw + heading)
  if len(ts) < 8:
    return None
  origin = np.array([xs[0], ys[0]], dtype=np.float64)
  agents = []
  for lid, hist in agent_hist.items():
    if len(hist["t"]) < 3:
      continue
    agents.append(make_track(
      lid[:16], np.array(hist["t"]), np.array(hist["x"]) - origin[0], np.array(hist["y"]) - origin[1],
      np.array(hist["yaw"]), kind=hist["kind"],
    ))
    if len(agents) >= 24:
      break
  return scene_from_ego(
    scene_id=f"waymo_perc_{path.stem[:48]}",
    source="waymo_perception",
    t=np.asarray(ts), xy=np.stack([np.asarray(xs) - origin[0], np.asarray(ys) - origin[1]], axis=1),
    yaw=np.asarray(yaws), v=np.zeros(len(ts)), agents=agents,
    tags=["waymo", "perception"],
  )


def load_perception_parquet(root: Path, max_scenes: int = 20) -> list[RealScene]:
  pose_dir = root / "vehicle_pose"
  box_dir = root / "lidar_box"
  if not pose_dir.exists():
    # search one level down
    cands = list(root.rglob("vehicle_pose"))
    if not cands:
      return []
    pose_dir = cands[0]
    box_dir = pose_dir.parent / "lidar_box"
  import pandas as pd
  scenes: list[RealScene] = []
  for pose_path in sorted(pose_dir.glob("*.parquet"))[:max_scenes]:
    pose = pd.read_parquet(pose_path)
    # v2 schema uses nested columns; accept a few common flattenings.
    if "world_from_vehicle.transform" in pose.columns:
      tf = np.stack(pose["world_from_vehicle.transform"].to_numpy())
      x = tf[:, 3]
      y = tf[:, 7]
    elif {"[WorldPoseComponent].world_from_vehicle.transform"}.issubset(pose.columns):
      tf = np.stack(pose["[WorldPoseComponent].world_from_vehicle.transform"].to_numpy())
      x = tf[:, 3]
      y = tf[:, 7]
    else:
      continue
    tcol = "key.frame_timestamp_micros" if "key.frame_timestamp_micros" in pose.columns else pose.columns[0]
    t = pose[tcol].to_numpy(dtype=np.float64)
    t = (t - t[0]) * (1e-6 if t[-1] > 1e5 else 1.0)
    xy = np.stack([x, y], axis=1)
    origin = xy[0].copy()
    yaw = np.zeros(len(xy))
    if len(xy) >= 2:
      yaw[:-1] = np.arctan2(np.diff(xy[:, 1]), np.diff(xy[:, 0]))
      yaw[-1] = yaw[-2]
    agents = []
    box_path = box_dir / pose_path.name
    if box_path.exists():
      boxes = pd.read_parquet(box_path)
      # Keep a compact subset; schema varies by flattening.
      id_col = next((c for c in boxes.columns if c.endswith("id") or c.endswith("object_id")), None)
      x_col = next((c for c in boxes.columns if c.endswith("center_x") or c.endswith("box.center.x")), None)
      y_col = next((c for c in boxes.columns if c.endswith("center_y") or c.endswith("box.center.y")), None)
      if id_col and x_col and y_col:
        for i, (tid, g) in enumerate(boxes.groupby(id_col)):
          agents.append(make_track(str(tid), np.arange(len(g)) * 0.1,
                                   g[x_col].to_numpy() - origin[0], g[y_col].to_numpy() - origin[1]))
          if i >= 23:
            break
    sc = scene_from_ego(
      scene_id=f"waymo_perc_{pose_path.stem}",
      source="waymo_perception",
      t=t, xy=xy - origin, yaw=yaw, v=np.zeros(len(t)), agents=agents,
      tags=["waymo", "perception"],
    )
    if sc is not None:
      scenes.append(sc)
  return scenes


def discover_waymo(root: Path | None = None) -> list[RealScene]:
  root = Path(root or DATA_ROOT) / "waymo"
  if not root.exists():
    return []
  scenes: list[RealScene] = []
  motion_files = sorted(p for p in root.rglob("*.tfrecord*") if "scenario" in str(p) or p.name.startswith("validation.tfrecord") or p.name.startswith("training.tfrecord"))
  if not motion_files:
    motion_files = sorted(p for p in root.rglob("*.tfrecord*") if not p.name.startswith("segment-") and "lidar" not in str(p))
  perc_files = sorted(p for p in root.rglob("segment-*.tfrecord*"))
  for tfrec in motion_files:
    scenes.extend(load_tfrecord_file(tfrec, max_scenes=12))
    if len([s for s in scenes if s.source == "waymo_motion"]) >= 80:
      break
  for tfrec in perc_files[:12]:
    sc = load_perception_tfrecord(tfrec)
    if sc is not None:
      scenes.append(sc)
  scenes.extend(load_perception_parquet(root))
  return scenes
