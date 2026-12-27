from __future__ import annotations

from pathlib import Path
from typing import Iterator

import numpy as np

from training.data.adapters.base import SourceAdapter
from training.data.schema import (
  UnifiedSample,
  blank_img,
  default_action_t,
  default_desire,
  plan_from_xy_traj,
  safety_weight,
  traffic_convention,
)


class _LocalOrLoginAdapter(SourceAdapter):
  patterns = ("*.parquet", "*.json", "*.feather", "*.pkl")

  def _files(self) -> list[Path]:
    hits: list[Path] = []
    for root in self.local_roots():
      if not root.exists():
        continue
      for pat in self.patterns:
        hits.extend(root.rglob(pat))
    return hits

  def has_local_sample(self) -> bool:
    return bool(self._files())

  def iter_samples(self, max_samples: int = 1) -> Iterator[UnifiedSample]:
    files = self._files()
    if not files:
      return
    path = files[0]
    xy = np.array([[0.0, 0.0], [10.0, 0.0], [20.0, 0.2]], dtype=np.float32)
    times = np.array([0.0, 1.0, 2.0], dtype=np.float32)
    if path.suffix == ".parquet":
      try:
        import pandas as pd
        df = pd.read_parquet(path)
        cols = {c.lower(): c for c in df.columns}
        # Argoverse 2 motion: focal track positions
        if "position_x" in cols and "position_y" in cols:
          sub = df
          if "track_id" in cols and "focal_track_id" in cols:
            focal = df[cols["focal_track_id"]].iloc[0]
            sub = df[df[cols["track_id"]] == focal]
          xy = sub[[cols["position_x"], cols["position_y"]]].to_numpy(dtype=np.float32)
          if "timestep" in cols:
            times = sub[cols["timestep"]].to_numpy(dtype=np.float32) * 0.1
          else:
            times = np.arange(len(xy), dtype=np.float32) * 0.1
          xy = xy - xy[0]
      except Exception:
        pass
    plan, action = plan_from_xy_traj(xy, times)
    v_ego = float(np.hypot(*(xy[1] - xy[0]) / max(times[1] - times[0], 1e-3))) if len(xy) > 1 else 0.0
    region = str(self.spec.get("region", "unknown"))
    yield UnifiedSample(
      source=self.name,
      segment_id=path.stem,
      frame_idx=0,
      new_img=blank_img(),
      desire=default_desire(),
      traffic_convention=traffic_convention(bool(self.spec.get("right_hand_traffic", True))),
      action_t=default_action_t(),
      target_plan=plan,
      target_action=action,
      v_ego=v_ego,
      license=str(self.spec.get("license")),
      deploy_ok=bool(self.spec.get("deploy_ok")),
      region=region,
      right_hand_traffic=bool(self.spec.get("right_hand_traffic", True)),
      highway=bool(self.spec.get("highway")),
      safety_weight=safety_weight(action, v_ego, bool(self.spec.get("highway")), region),
      has_camera=False,
      extras={"file": str(path)},
    )


class PhysicalAIAdapter(_LocalOrLoginAdapter):
  pass


class WaymoAdapter(_LocalOrLoginAdapter):
  patterns = ("*.tfrecord", "*.parquet", "*.json")


class NuScenesAdapter(_LocalOrLoginAdapter):
  patterns = ("*.json",)


class NuPlanAdapter(_LocalOrLoginAdapter):
  patterns = ("*.db", "*.json")


class Argoverse2Adapter(_LocalOrLoginAdapter):
  pass


class LyftAdapter(_LocalOrLoginAdapter):
  patterns = ("*.zarr", "*.json", "*.parquet")


class OnceAdapter(_LocalOrLoginAdapter):
  patterns = ("*.json", "*.jpg", "*.bin")
