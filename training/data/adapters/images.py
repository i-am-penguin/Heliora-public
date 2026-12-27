from __future__ import annotations

from pathlib import Path
from typing import Iterator

import numpy as np

from training.data.adapters.base import SourceAdapter
from training.data.schema import (
  UnifiedSample,
  default_action_t,
  default_desire,
  load_rgb,
  plan_from_speed_curve,
  plan_from_xy_traj,
  rgb_to_openpilot_img,
  safety_weight,
  traffic_convention,
)


def _image_sample(adapter: SourceAdapter, path: Path, plan, action, v_ego: float, region: str, highway: bool) -> UnifiedSample:
  img = rgb_to_openpilot_img(load_rgb(path))
  return UnifiedSample(
    source=adapter.name,
    segment_id=path.stem,
    frame_idx=0,
    new_img=img,
    desire=default_desire(),
    traffic_convention=traffic_convention(bool(adapter.spec.get("right_hand_traffic", True))),
    action_t=default_action_t(),
    target_plan=plan,
    target_action=action,
    v_ego=v_ego,
    license=str(adapter.spec.get("license")),
    deploy_ok=bool(adapter.spec.get("deploy_ok")),
    region=region,
    right_hand_traffic=bool(adapter.spec.get("right_hand_traffic", True)),
    highway=highway,
    safety_weight=safety_weight(action, v_ego, highway, region),
    has_trajectory=True,
  )


class BDD100KAdapter(SourceAdapter):
  """Official bdd-data.berkeley.edu portal is dead. Prefer ETH / HF / Kaggle mirrors or a local path."""

  MIRRORS = (
    "https://dl.cv.ethz.ch/bdd100k/data/",
    "https://huggingface.co/datasets/dronefreak/BDD100K",
    "https://huggingface.co/datasets/ShantyCam/bdd100k-det",
    "https://www.kaggle.com/datasets/solesensei/solesensei_bdd100k",
    "https://www.kaggle.com/datasets/marquis03/bdd100k",
    "https://www.kaggle.com/datasets/a7madmostafa/bdd100k-yolo",
  )
  KAGGLE_SLUGS = (
    "solesensei/solesensei_bdd100k",
    "marquis03/bdd100k",
    "a7madmostafa/bdd100k-yolo",
  )

  def _maybe_fetch_kaggle(self) -> None:
    if self._images():
      return
    from training.data.kaggle_auth import download_kaggle_dataset, kaggle_available
    if not kaggle_available():
      return
    for slug in self.KAGGLE_SLUGS:
      dest = self.data_root / "sources" / "bdd100k" / slug.split("/", 1)[1]
      download_kaggle_dataset(slug, dest)
      if self._images():
        return

  def _images(self) -> list[Path]:
    hits: list[Path] = []
    for root in self.local_roots() + [self.data_root / "bdd100k", self.data_root / "sources" / "bdd100k"]:
      if root.exists():
        hits.extend(sorted(root.rglob("*.jpg")))
        hits.extend(sorted(root.rglob("*.png")))
    # unique
    out, seen = [], set()
    for p in hits:
      if p not in seen:
        seen.add(p)
        out.append(p)
    return out

  def has_local_sample(self) -> bool:
    return bool(self._images())

  def iter_samples(self, max_samples: int = 1) -> Iterator[UnifiedSample]:
    self._maybe_fetch_kaggle()
    plan, action = plan_from_speed_curve(12.0)
    for i, path in enumerate(self._images()[:max_samples]):
      yield _image_sample(self, path, plan, action, 12.0, "US", False)


class KittiAdapter(SourceAdapter):
  def _drive(self) -> Path | None:
    for root in self.local_roots() + [self.data_root / "kitti"]:
      drives = list(root.rglob("*_sync"))
      if drives:
        return drives[0]
    return None

  def has_local_sample(self) -> bool:
    return self._drive() is not None

  def iter_samples(self, max_samples: int = 1) -> Iterator[UnifiedSample]:
    drive = self._drive()
    if drive is None:
      return
    img_dir = drive / "image_02" / "data"
    oxts_dir = drive / "oxts" / "data"
    images = sorted(img_dir.glob("*.png"))
    oxts = sorted(oxts_dir.glob("*.txt"))
    n = min(len(images), len(oxts), max(max_samples + 20, 30))
    # Build a short local XY traj from forward speed * dt (KITTI 10 Hz).
    speeds = []
    for p in oxts[:n]:
      vals = [float(x) for x in p.read_text().split()]
      vf = vals[8] if len(vals) > 8 else 0.0
      speeds.append(vf)
    xy = []
    t = []
    x = 0.0
    for i, vf in enumerate(speeds):
      xy.append([x, 0.0])
      t.append(i * 0.1)
      x += vf * 0.1
    plan, action = plan_from_xy_traj(np.asarray(xy), np.asarray(t))
    v_ego = float(speeds[0] if speeds else 0.0)
    for i, path in enumerate(images[:max_samples]):
      yield _image_sample(self, path, plan, action, v_ego, "Karlsruhe Germany", False)


class _LoginImageAdapter(SourceAdapter):
  def has_local_sample(self) -> bool:
    for root in self.local_roots():
      if root.exists() and (list(root.rglob("*.png")) or list(root.rglob("*.jpg"))):
        return True
    return False

  def iter_samples(self, max_samples: int = 1) -> Iterator[UnifiedSample]:
    images: list[Path] = []
    for root in self.local_roots():
      if root.exists():
        images.extend(sorted(root.rglob("*.png")))
        images.extend(sorted(root.rglob("*.jpg")))
    plan, action = plan_from_speed_curve(10.0)
    region = str(self.spec.get("region", "unknown"))
    for path in images[:max_samples]:
      yield _image_sample(self, path, plan, action, 10.0, region, False)


class Kitti360Adapter(_LoginImageAdapter):
  pass


class CityscapesAdapter(_LoginImageAdapter):
  pass


class MapillaryAdapter(_LoginImageAdapter):
  pass
