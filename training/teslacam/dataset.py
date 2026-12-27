"""Loader that exposes TeslaCam samples in the same shape as training/data/comma2k19.py.

  from training.teslacam.dataset import iter_teslacam_samples
  for s in iter_teslacam_samples("/path/to/heliora_teslacam_out"):
      s.new_img, s.target_plan, ...   # identical fields/dtypes to SegmentSample
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import numpy as np
import pandas as pd


@dataclass
class TeslaCamSample:
  """Field-compatible with training.data.comma2k19.SegmentSample, plus TeslaCam extras."""
  segment_id: str
  frame_idx: int
  new_img: np.ndarray            # [2, 6, 128, 256] uint8
  desire: np.ndarray             # [8] float32
  traffic_convention: np.ndarray  # [1, 2] float32
  action_t: np.ndarray           # [1, 2] float32
  target_plan: np.ndarray        # [33, 15] float32
  target_action: np.ndarray      # [2] float32
  v_ego: float
  flags: dict                    # filtering flags, see README
  side_frames: dict              # camera -> [6, 128, 256] uint8 (adjacent-vehicle context)


def find_sample_files(root: str | Path) -> list[Path]:
  # *.traj.npz holds the per-frame trajectory written for the comma2k19 export, not samples
  return sorted(p for p in Path(root).rglob("*.npz") if not p.name.endswith(".traj.npz"))


def iter_teslacam_samples(root: str | Path, exclude_autopilot: bool = False, exclude_lane_changes: bool = False,
                         only_usable: bool = True, frame_stride: int = 1) -> Iterator[TeslaCamSample]:
  for npz in find_sample_files(root):
    sid = npz.stem
    idx_path = npz.with_name(f"{sid}.index.csv")
    index = pd.read_csv(idx_path) if idx_path.exists() else None
    with np.load(npz) as d:
      n = len(d["v_ego"])
      side_keys = [k for k in d.files if k.startswith("side_")]
      # Materialise each array once; indexing an NpzFile lazily can be costly per element.
      cols = {k: d[k] for k in d.files}
      flag_keys = [k for k in cols if k.startswith("flag_") or k == "usable_for_training"]
      for i in range(0, n, max(1, frame_stride)):
        flags = {k[5:] if k.startswith("flag_") else k: bool(cols[k][i]) for k in flag_keys}
        if only_usable and not flags.get("usable_for_training", True):
          continue
        if exclude_autopilot and flags.get("autopilot_engaged", False):
          continue
        if exclude_lane_changes and flags.get("lane_change", False):
          continue
        seg = str(index["group_id"].iloc[i]) if index is not None and len(index) > i else sid
        yield TeslaCamSample(
          segment_id=f"teslacam/{seg}",
          frame_idx=int(cols["frame_idx"][i]),
          new_img=np.array(cols["new_img"][i], copy=True),
          desire=np.array(cols["desire"][i], copy=True),
          traffic_convention=np.array(cols["traffic_convention"][i], copy=True),
          action_t=np.array(cols["action_t"][i], copy=True),
          target_plan=np.array(cols["target_plan"][i], copy=True),
          target_action=np.array(cols["target_action"][i], copy=True),
          v_ego=float(cols["v_ego"][i]),
          flags=flags,
          side_frames={k[5:]: np.array(cols[k][i], copy=True) for k in side_keys},
        )
      del cols
