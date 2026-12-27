"""Segment scoring helpers for laneless / faded fine-tune sampling.

Used as a hand-off with training/config/laneless_sampling.yaml. Does not train.
"""
from __future__ import annotations

from typing import Any


def segment_weight(meta: dict[str, Any], cfg: dict[str, Any] | None = None) -> float:
  """Return a sampling weight for one segment from cheap metadata."""
  cfg = cfg or {}
  sampling = cfg.get("sampling", {})
  w = float(sampling.get("default_weight", 1.0))
  median_prob = meta.get("median_lane_prob")
  night = bool(meta.get("night", False))
  sand = bool(meta.get("sand", False))
  construction = bool(meta.get("construction", False))
  if median_prob is not None:
    p = float(median_prob)
    if p < 0.45:
      w *= float(sampling.get("laneless_weight", 3.5))
    elif p < 0.70:
      w *= float(sampling.get("faded_weight", 2.8))
  if night and (median_prob is None or float(median_prob) < 0.5):
    w *= float(sampling.get("night_unmarked_weight", 3.0)) / max(w, 1.0) * w
    w = max(w, float(sampling.get("night_unmarked_weight", 3.0)))
  if sand:
    w = max(w, float(sampling.get("sand_covered_weight", 2.6)))
  if construction:
    w = max(w, float(sampling.get("construction_conflict_weight", 2.5)))
  return float(w)
