"""Per-frame telemetry tables built from Tesla SEI metadata.

One row per video frame of a clip. Columns (see README for units):
  session_id, group_id, camera, clip, frame_idx, t_clip (s), t_session (s), sei_present,
  version, gear_state, gear, frame_seq_no, vehicle_speed_mps, speed_signed_mps,
  accelerator_pedal_position, steering_wheel_angle, blinker_on_left, blinker_on_right,
  brake_applied, autopilot_state, autopilot, latitude_deg, longitude_deg, heading_deg,
  linear_acceleration_mps2_x/y/z
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from training.teslacam.ingest import ClipGroup
from training.teslacam.sei import AUTOPILOT_NAMES, GEAR_NAMES, SEI_COLUMNS, extract_sei_track


def clip_telemetry(path: str | Path, camera: str = "front") -> pd.DataFrame:
  tr = extract_sei_track(path)
  rows = []
  for i, m in enumerate(tr.sei):
    row = {"camera": camera, "clip": Path(path).name, "frame_idx": i,
           "t_clip": float(tr.frame_times[i]) if i < len(tr.frame_times) else i / 30.0,
           "sei_present": m is not None}
    src = m or {}
    for c in SEI_COLUMNS:
      row[c] = src.get(c, np.nan if m is None else None)
    rows.append(row)
  df = pd.DataFrame(rows)
  return _postprocess(df)


def _postprocess(df: pd.DataFrame) -> pd.DataFrame:
  if df.empty:
    return df
  present = df["sei_present"].to_numpy(bool)
  # forward/backward fill short SEI gaps so downstream integration stays continuous
  cols = [c for c in SEI_COLUMNS if c in df.columns]
  if present.any():
    sub = df[cols].astype(object)
    sub.loc[~present, :] = None
    df[cols] = sub.infer_objects().ffill().bfill()
  df["gear"] = df["gear_state"].map(lambda g: GEAR_NAMES.get(int(g), str(g)) if pd.notna(g) else None)
  df["autopilot"] = df["autopilot_state"].map(lambda g: AUTOPILOT_NAMES.get(int(g), str(g)) if pd.notna(g) else None)
  spd = df["vehicle_speed_mps"].astype(float).abs()
  sign = np.where(df["gear_state"].fillna(1).astype(int) == 2, -1.0, 1.0)
  df["speed_signed_mps"] = spd * sign
  # GPS absent is encoded as 0/0 by proto3 default; treat as missing
  gps_missing = (df["latitude_deg"].abs() < 1e-9) & (df["longitude_deg"].abs() < 1e-9)
  df.loc[gps_missing, ["latitude_deg", "longitude_deg"]] = np.nan
  return df


def session_telemetry(session: list[ClipGroup], session_id: str, camera: str = "front") -> pd.DataFrame:
  """Concatenate one camera's telemetry across consecutive minute groups of a session."""
  parts = []
  t0 = session[0].start_time
  for g in session:
    ci = g.clips.get(camera)
    if ci is None or not ci.ok:
      continue
    df = clip_telemetry(ci.path, camera)
    if df.empty:
      continue
    df.insert(0, "group_id", g.group_id)
    offset = (g.start_time - t0).total_seconds()
    df["t_session"] = df["t_clip"] + offset
    parts.append(df)
  if not parts:
    return pd.DataFrame()
  out = pd.concat(parts, ignore_index=True)
  out.insert(0, "session_id", session_id)
  return out


def write_table(df: pd.DataFrame, path: str | Path) -> Path:
  """Write parquet if pyarrow is available and the suffix asks for it, else CSV."""
  path = Path(path)
  path.parent.mkdir(parents=True, exist_ok=True)
  if path.suffix == ".parquet":
    try:
      df.to_parquet(path, index=False)
      return path
    except (ImportError, ValueError):
      path = path.with_suffix(".csv")
  df.to_csv(path, index=False)
  return path
