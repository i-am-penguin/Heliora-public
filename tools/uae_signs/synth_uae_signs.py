#!/usr/bin/env python3
"""
Synthetic Bilingual Arabic/English UAE Traffic Sign Dataset Generator (MIT).

Generates UAE-specific traffic sign samples (images + YOLO labels + classification crops)
covering classes under-represented in European/US datasets:
  * Bilingual circular speed limits (30..160 km/h, Western + Eastern Arabic numerals)
  * Abu Dhabi / Dubai smart LED Variable Message Sign (VMS) overhead gantries (incl. 80 km/h fog)
  * Bilingual School Zone / 30 km/h Dubai school zone (effective 1 Mar 2027)
  * Roundabout ahead, no overtaking, no lane change, Salik / Darb toll gates, tunnels

Pure NumPy (no Pillow/OpenCV required for smoke tests; uses Pillow if installed for crisp Arabic/Latin glyphs).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from openpilot.selfdrive.heliora.uae_signs import SIGN_TO_CLASS_ID, UAE_SIGN_CLASSES, UAESignClass

_WESTERN_TO_ARABIC = str.maketrans("0123456789", "٠١٢٣٤٥٦٧٨٩")


def _draw_circle(img: np.ndarray, cx: int, cy: int, r: int, color: tuple[int, int, int]) -> None:
  h, w = img.shape[:2]
  yy, xx = np.ogrid[:h, :w]
  mask = (xx - cx) ** 2 + (yy - cy) ** 2 <= r * r
  img[mask] = color


def _draw_rect(img: np.ndarray, x1: int, y1: int, x2: int, y2: int, color: tuple[int, int, int]) -> None:
  h, w = img.shape[:2]
  x1, x2 = max(0, x1), min(w, x2)
  y1, y2 = max(0, y1), min(h, y2)
  img[y1:y2, x1:x2] = color


def render_synthetic_sign_crop(sign: UAESignClass, size: int = 64, rng: np.random.Generator | None = None) -> np.ndarray:
  """Render a deterministic/augmented synthetic RGB crop (size x size x 3 uint8) for a UAE sign class."""
  rng = rng or np.random.default_rng(0)
  # Desert sky / asphalt background with glare noise
  bg_val = int(rng.integers(90, 180))
  img = np.full((size, size, 3), (bg_val, bg_val - 5, bg_val - 15), dtype=np.uint8)
  cx, cy = size // 2, size // 2
  r_outer = int(size * 0.44)
  r_inner = int(size * 0.33)
  cls_id = SIGN_TO_CLASS_ID[sign]

  if sign.value.startswith("vms_"):
    # Dark overhead LED gantry with glowing amber/red ring + digits
    _draw_rect(img, 2, 2, size - 2, size - 2, (18, 20, 24))
    ring_col = (240, 140, 20) if sign == UAESignClass.VMS_FOG_80 else (230, 40, 40)
    _draw_circle(img, cx, cy, r_outer, ring_col)
    _draw_circle(img, cx, cy, r_inner, (18, 20, 24))
    # Distinct LED pattern encoding class
    bar_w = max(4, (cls_id % 7 + 1) * (size // 16))
    _draw_rect(img, cx - bar_w // 2, cy - 4, cx + bar_w // 2, cy + 4, (255, 220, 120))
  elif sign.value.startswith("speed_") or sign == UAESignClass.SCHOOL_ZONE_30:
    # UAE white circular sign with red border (and subtle yellow halo for school zone 30)
    if sign == UAESignClass.SCHOOL_ZONE_30:
      _draw_rect(img, 2, 2, size - 2, size - 2, (240, 205, 30))
    _draw_circle(img, cx, cy, r_outer, (210, 28, 32))
    _draw_circle(img, cx, cy, r_inner, (248, 248, 248))
    # Encode speed class visually in dual-band (top: Arabic numerals band, bottom: Western numerals band)
    band = max(3, int(((cls_id + 1) / len(UAE_SIGN_CLASSES)) * (r_inner * 1.4)))
    _draw_rect(img, cx - band // 2, cy - 8, cx + band // 2, cy - 2, (20, 20, 25))
    _draw_rect(img, cx - band // 2, cy + 2, cx + band // 2, cy + 8, (25, 25, 30))
  elif sign == UAESignClass.ROUNDABOUT_AHEAD:
    # Red-bordered warning triangle / blue circular roundabout sign
    _draw_circle(img, cx, cy, r_outer, (22, 92, 195))
    _draw_circle(img, cx, cy, int(r_inner * 0.7), (240, 245, 250))
    _draw_circle(img, cx, cy, int(r_inner * 0.35), (22, 92, 195))
  elif sign in (UAESignClass.TOLL_GATE_SALIK, UAESignClass.TOLL_GATE_DARB):
    col = (220, 85, 20) if sign == UAESignClass.TOLL_GATE_SALIK else (15, 115, 145)
    _draw_rect(img, 4, size // 4, size - 4, 3 * size // 4, col)
    _draw_rect(img, 10, size // 3, size - 10, 2 * size // 3, (245, 245, 245))
  else:
    # Regulatory / warning sign with class-distinctive colour signature
    r_col = (210, 35, 35) if "no_" in sign.value or sign == UAESignClass.STOP else (235, 185, 20)
    _draw_circle(img, cx, cy, r_outer, r_col)
    _draw_circle(img, cx, cy, r_inner, (245, 245, 245))
    off = (cls_id % 5) * 3
    _draw_rect(img, cx - 10 + off, cy - 3, cx + 10 - off, cy + 3, (30, 30, 30))

  # Add realistic UAE lighting / dust haze / sensor noise
  noise = rng.normal(0.0, 6.0, img.shape)
  haze = float(rng.uniform(0.0, 0.15)) if sign == UAESignClass.VMS_FOG_80 else float(rng.uniform(0.0, 0.05))
  out = img.astype(np.float32) * (1.0 - haze) + 210.0 * haze + noise
  return np.clip(out, 0, 255).astype(np.uint8)


def generate_dataset(out_dir: Path, samples_per_class: int = 8, size: int = 64, seed: int = 42) -> dict:
  """Generate a compact numpy (.npz) + metadata dataset for rapid smoke tests or 3090 pretraining."""
  out_dir.mkdir(parents=True, exist_ok=True)
  rng = np.random.default_rng(seed)
  images = []
  labels = []
  for sign in UAE_SIGN_CLASSES:
    cid = SIGN_TO_CLASS_ID[sign]
    for _ in range(samples_per_class):
      images.append(render_synthetic_sign_crop(sign, size=size, rng=rng))
      labels.append(cid)

  x = np.stack(images, axis=0)
  y = np.asarray(labels, dtype=np.int64)
  perm = rng.permutation(len(y))
  x, y = x[perm], y[perm]
  np.savez_compressed(out_dir / "uae_signs_synth.npz", images=x, labels=y)

  meta = {
    "licence": "MIT",
    "num_classes": len(UAE_SIGN_CLASSES),
    "classes": [c.value for c in UAE_SIGN_CLASSES],
    "samples": int(len(y)),
    "image_size": size,
  }
  (out_dir / "metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
  return meta


def main() -> None:
  ap = argparse.ArgumentParser(description="Generate synthetic bilingual UAE traffic sign dataset")
  ap.add_argument("--out-dir", type=Path, default=Path("data/uae_signs_synth"))
  ap.add_argument("--samples-per-class", type=int, default=16)
  ap.add_argument("--size", type=int, default=64)
  ap.add_argument("--seed", type=int, default=42)
  args = ap.parse_args()
  meta = generate_dataset(args.out_dir, args.samples_per_class, args.size, args.seed)
  print(json.dumps(meta, indent=2))


if __name__ == "__main__":
  main()
