"""OpenDV-YouTube adapter + stock-Scarab pseudo-label hook.

Videos stay under YouTube ToS. This adapter reads the public CSV, prefers
Middle-East / right-hand-traffic rows, and only opens a clip after the owner
has downloaded it locally. It never bulk-fetches YouTube.
"""
from __future__ import annotations

import csv
from pathlib import Path
from typing import Iterator

from training.data.adapters.base import SourceAdapter
from training.data.comma2k19 import decode_hevc_yuv420p
from training.data.schema import (
  UnifiedSample,
  blank_img,
  default_action_t,
  default_desire,
  is_middle_east,
  plan_from_speed_curve,
  safety_weight,
  traffic_convention,
)


LHT_AREAS = ("united kingdom", "japan", "india", "australia", "thailand", "indonesia", "south africa")


class OpenDVAdapter(SourceAdapter):
  def _csv(self) -> Path | None:
    roots = self.local_roots() + [self.data_root / "sources" / "opendv", self.data_root / "opendv"]
    for root in roots:
      p = root / "OpenDV-YouTube.csv"
      if p.exists():
        return p
    return None

  def has_local_sample(self) -> bool:
    return self._csv() is not None

  def ranked_rows(self) -> list[dict]:
    path = self._csv()
    if path is None:
      return []
    with path.open(newline="", encoding="utf-8", errors="replace") as f:
      rows = list(csv.DictReader(f))

    def score(row: dict) -> tuple:
      area = row.get("Nation or Area (Inferred by GPT)", "")
      title = row.get("Title", "")
      me = is_middle_east(area) or is_middle_east(title)
      rht = not any(x in area.lower() for x in LHT_AREAS)
      highway = "highway" in title.lower() or "motorway" in title.lower() or "freeway" in title.lower()
      mini = (row.get("Mini / Full Set") or "").lower() == "mini"
      return (int(me), int(rht), int(highway), int(mini))

    return sorted(rows, key=score, reverse=True)

  def iter_samples(self, max_samples: int = 1) -> Iterator[UnifiedSample]:
    rows = self.ranked_rows()
    n = 0
    video_root = self.data_root / "sources" / "opendv" / "videos"
    for row in rows:
      area = row.get("Nation or Area (Inferred by GPT)", "unknown")
      title = row.get("Title", "")
      vid = row.get("VideoID", "")
      rht = not any(x in area.lower() for x in LHT_AREAS)
      highway = any(k in title.lower() for k in ("highway", "motorway", "freeway", "driving"))
      img = blank_img()
      local_vid = None
      if video_root.exists():
        hits = list(video_root.rglob(f"{vid}.*"))
        local_vid = hits[0] if hits else None
      if local_vid is not None:
        try:
          frames = decode_hevc_yuv420p(local_vid, max_frames=4)
          img = __import__("numpy").stack([frames[0], frames[0]], axis=0)
        except Exception:
          img = blank_img()
      # Pseudo-label: constant-speed prior until a local clip is teacher-labeled
      # by frozen stock Scarab (see pseudo_label_clip).
      plan, action = plan_from_speed_curve(16.0 if highway else 11.0)
      region = area
      yield UnifiedSample(
        source=self.name,
        segment_id=vid or title,
        frame_idx=0,
        new_img=img,
        desire=default_desire(),
        traffic_convention=traffic_convention(rht),
        action_t=default_action_t(),
        target_plan=plan,
        target_action=action,
        v_ego=16.0 if highway else 11.0,
        license=str(self.spec.get("license")),
        deploy_ok=False,
        region=region,
        right_hand_traffic=rht,
        highway=highway,
        safety_weight=safety_weight(action, 16.0 if highway else 11.0, highway, region),
        has_camera=local_vid is not None,
        extras={
          "title": title,
          "link": row.get("Link"),
          "mini": row.get("Mini / Full Set"),
          "youtube_tos": True,
          "local_video": str(local_vid) if local_vid else None,
        },
      )
      n += 1
      if n >= max_samples:
        return


def pseudo_label_clip(video_path: Path, stock_onnx: Path) -> dict:
  """Run frozen stock Scarab over a locally downloaded OpenDV clip.

  Returns per-frame stock plan/action that a later fine-tune can distill.
  Deployed weights must not consume these labels.
  """
  from training.models.scarab_policy import FeatureExtractorONNX
  import numpy as np

  frames = decode_hevc_yuv420p(video_path, max_frames=40)
  ext = FeatureExtractorONNX(stock_onnx, use_cuda=False)
  plans, acts = [], []
  desire = default_desire()
  tc = traffic_convention(True)
  at = default_action_t()
  for fr in frames:
    img = np.stack([fr, fr], axis=0)
    out = ext.step(img, desire, tc, at)
    plans.append(out["plan_raw"])
    acts.append(out["action_raw"])
  ext.close()
  return {"plan_raw": np.stack(plans), "action_raw": np.stack(acts), "teacher": "stock_scarab"}
