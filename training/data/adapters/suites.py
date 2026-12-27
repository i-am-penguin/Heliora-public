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
  """Gated HF dataset. Uses HF_TOKEN when set; otherwise only a local copy."""

  def has_local_sample(self) -> bool:
    return super().has_local_sample()

  def missing_reason(self) -> str:
    from training.data.hf_auth import hf_token
    if hf_token():
      return f"{self.name}: HF_TOKEN is set, but no local PhysicalAI files were found under {self.local_roots()}"
    return (
      f"{self.name}: Hugging Face blocks automated signup. "
      "Use an existing account, accept the NVIDIA AV license, set HF_TOKEN, "
      "or point PHYSICALAI_ROOT at a local copy. Ungated sources still load without a token."
    )


class GatedHFAdapter(_LocalOrLoginAdapter):
  """Hugging Face gated dataset. Needs HF_TOKEN after the owner accepts the gate."""

  def missing_reason(self) -> str:
    from training.data.hf_auth import hf_token
    repo = self.spec.get("hf_repo", self.name)
    if hf_token():
      return f"{self.name}: HF_TOKEN is set, but no local files were found under {self.local_roots()}"
    return (
      f"{self.name}: {repo} is gated. Accept the dataset terms on Hugging Face, "
      "set HF_TOKEN, or point the local path env at a downloaded copy."
    )


class DrivingDojoAdapter(GatedHFAdapter):
  patterns = ("*.json", "*.mp4", "*.tar.gz", "*.parquet")


class RoadDataAdapter(GatedHFAdapter):
  patterns = ("*.json", "*.csv", "*.mp4", "*.txt")


class WaymoAdapter(_LocalOrLoginAdapter):
  patterns = ("*.tfrecord", "*.parquet", "*.json")


class NuScenesAdapter(_LocalOrLoginAdapter):
  """nuScenes is downloaded on the owner's PC. Point NUSCENES_ROOT or --local-path at that folder."""

  patterns = ("*.json", "*.jpg", "*.png")

  def _version_dir(self) -> Path | None:
    for root in self.local_roots():
      if not root.exists():
        continue
      for name in ("v1.0-mini", "v1.0-trainval", "v1.0-test"):
        if (root / name).is_dir():
          return root / name
      if (root / "sample.json").exists() or (root / "ego_pose.json").exists():
        return root
    return None

  def has_local_sample(self) -> bool:
    if self._version_dir() is not None:
      return True
    return super().has_local_sample()

  def iter_samples(self, max_samples: int = 1) -> Iterator[UnifiedSample]:
    version = self._version_dir()
    images: list[Path] = []
    for root in self.local_roots():
      if root.exists():
        images.extend(sorted(root.rglob("samples/CAM_FRONT/*.jpg")))
        images.extend(sorted(root.rglob("CAM_FRONT/*.jpg")))
    xy = np.array([[0.0, 0.0], [8.0, 0.0], [16.0, 0.1]], dtype=np.float32)
    times = np.array([0.0, 1.0, 2.0], dtype=np.float32)
    if version is not None and (version / "ego_pose.json").exists():
      try:
        import json
        poses = json.loads((version / "ego_pose.json").read_text())
        poses = sorted(poses, key=lambda p: p.get("timestamp", 0))[:40]
        if len(poses) >= 2:
          t0 = poses[0]["timestamp"]
          origin = np.array(poses[0]["translation"][:2], dtype=np.float32)
          xy = np.stack([np.array(p["translation"][:2], dtype=np.float32) - origin for p in poses])
          times = np.array([(p["timestamp"] - t0) / 1e6 for p in poses], dtype=np.float32)
      except Exception:
        pass
    plan, action = plan_from_xy_traj(xy, times)
    v_ego = float(np.hypot(*(xy[1] - xy[0]) / max(float(times[1] - times[0]), 1e-3))) if len(xy) > 1 else 0.0
    region = str(self.spec.get("region", "unknown"))
    n = 0
    if images:
      from training.data.schema import load_rgb, rgb_to_openpilot_img
      for path in images[:max_samples]:
        img = rgb_to_openpilot_img(load_rgb(path))
        yield UnifiedSample(
          source=self.name,
          segment_id=path.stem,
          frame_idx=0,
          new_img=img,
          desire=default_desire(),
          traffic_convention=traffic_convention(True),
          action_t=default_action_t(),
          target_plan=plan,
          target_action=action,
          v_ego=v_ego,
          license=str(self.spec.get("license")),
          deploy_ok=False,
          region=region,
          safety_weight=safety_weight(action, v_ego, False, region),
          extras={"local_root": str(self.local_roots()[0]), "version": str(version) if version else None},
        )
        n += 1
      return
    if version is not None or self._files():
      yield UnifiedSample(
        source=self.name,
        segment_id=version.name if version is not None else self._files()[0].stem,
        frame_idx=0,
        new_img=blank_img(),
        desire=default_desire(),
        traffic_convention=traffic_convention(True),
        action_t=default_action_t(),
        target_plan=plan,
        target_action=action,
        v_ego=v_ego,
        license=str(self.spec.get("license")),
        deploy_ok=False,
        region=region,
        safety_weight=safety_weight(action, v_ego, False, region),
        has_camera=False,
        extras={"version": str(version) if version else None},
      )


class NuPlanAdapter(_LocalOrLoginAdapter):
  patterns = ("*.db", "*.json")


class Argoverse2Adapter(_LocalOrLoginAdapter):
  pass


class LyftAdapter(_LocalOrLoginAdapter):
  patterns = ("*.zarr", "*.json", "*.parquet")
  KAGGLE_SLUG = "philculliton/lyft-full-training-set"

  def _maybe_fetch_kaggle(self) -> None:
    if self._files():
      return
    from training.data.kaggle_auth import download_kaggle_dataset, kaggle_available
    if not kaggle_available():
      return
    download_kaggle_dataset(self.KAGGLE_SLUG, self.data_root / "sources" / "lyft_level5")

  def has_local_sample(self) -> bool:
    return super().has_local_sample()

  def iter_samples(self, max_samples: int = 1):
    self._maybe_fetch_kaggle()
    yield from super().iter_samples(max_samples=max_samples)

  def missing_reason(self) -> str:
    return (
      "lyft_level5: register at woven.toyota, or download Kaggle philculliton/lyft-full-training-set "
      "with KAGGLE_USERNAME/KAGGLE_KEY or ~/.kaggle/kaggle.json, or set a local path."
    )


class OnceAdapter(_LocalOrLoginAdapter):
  patterns = ("*.json", "*.jpg", "*.bin")
