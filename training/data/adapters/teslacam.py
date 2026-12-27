"""TeslaCam source: prepare_teslacam writes comma2k19-style segments, then reuse that loader."""
from __future__ import annotations

import os
from pathlib import Path
from typing import Iterator

from training.data.adapters.comma import _wrap
from training.data.adapters.base import SourceAdapter
from training.data.comma2k19 import find_comma2k19_segments, iter_comma2k19_segment
from training.data.schema import UnifiedSample


class TeslaCamAdapter(SourceAdapter):
  def _raw_dir(self) -> Path | None:
    env = os.environ.get("TESLACAM_DIR", "").strip()
    candidates = []
    if self.local_path is not None:
      candidates.append(self.local_path)
    if env:
      candidates.append(Path(env))
    candidates.extend(self.local_roots())
    for p in candidates:
      if p.exists() and (any(p.rglob("*-front.mp4")) or (p / "RecentClips").exists() or (p / "SavedClips").exists()):
        return p
    return None

  def _prepared_dir(self) -> Path:
    return self.data_root / "teslacam_segments"

  def _ensure_prepared(self) -> Path | None:
    prepared = self._prepared_dir()
    if find_comma2k19_segments(prepared):
      return prepared
    raw = self._raw_dir()
    if raw is None:
      # Already-converted comma2k19-style tree
      for root in self.local_roots():
        if find_comma2k19_segments(root):
          return root
      return None
    from training.teslacam.ingest import prepare_teslacam
    prepare_teslacam(raw, prepared)
    return prepared if find_comma2k19_segments(prepared) else None

  def has_local_sample(self) -> bool:
    if find_comma2k19_segments(self._prepared_dir()):
      return True
    if self._raw_dir() is not None:
      return True
    return any(find_comma2k19_segments(root) for root in self.local_roots() if root.exists())

  def iter_samples(self, max_samples: int = 1) -> Iterator[UnifiedSample]:
    root = self._ensure_prepared()
    if root is None:
      return
    n = 0
    for seg in find_comma2k19_segments(root):
      for sample in iter_comma2k19_segment(seg, max_frames=80, frame_stride=4):
        if not sample.emit:
          continue
        yield _wrap(sample, self.name, self.spec, "UAE Tesla Model Y TeslaCam", True)
        n += 1
        if n >= max_samples:
          return

  def missing_reason(self) -> str:
    return (
      "teslacam: set TESLACAM_DIR to the Tesla USB folder, or point --local-path teslacam=/path. "
      "prepare_teslacam writes comma2k19-style segments under teslacam_segments/."
    )
