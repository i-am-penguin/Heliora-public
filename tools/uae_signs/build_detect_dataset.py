#!/usr/bin/env python3
"""Build a YOLO-format UAE sign detection dataset.

Composites procedurally rendered UAE signs onto road backgrounds (real
Wikimedia photos when available, otherwise procedural UAE highway scenes)
and applies perspective, blur, glare, night, sand-haze and occlusion.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageEnhance, ImageFilter

from openpilot.selfdrive.heliora.uae_signs import SIGN_TO_CLASS_ID, UAE_SIGN_CLASSES, UAESignClass
from tools.uae_signs.render_uae_signs import render_non_uae_distractor, render_sign

# ArTS (Saudi, CC BY 4.0) class prefixes mapped onto Heliora UAE classes.
ARTS_CLASS_MAP = {
  "speed_30": UAESignClass.SPEED_30,
  "speed_40": UAESignClass.SPEED_40,
  "speed_50": UAESignClass.SPEED_50,
  "speed_60": UAESignClass.SPEED_60,
  "speed_80": UAESignClass.SPEED_80,
  "speed_100": UAESignClass.SPEED_100,
  "stop": UAESignClass.STOP,
  "overtaking_is_forbidden": UAESignClass.NO_OVERTAKING,
  "rotor": UAESignClass.ROUNDABOUT_AHEAD,
}

IMG_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def _list_images(folder: Path | None) -> list[Path]:
  if folder is None or not folder.exists():
    return []
  return sorted(p for p in folder.rglob("*") if p.suffix.lower() in IMG_EXTS)


def procedural_background(w: int, h: int, rng: np.random.Generator) -> np.ndarray:
  """UAE highway: pale desert sky, sand shoulders, dark asphalt, white lane lines."""
  img = np.zeros((h, w, 3), dtype=np.uint8)
  horizon = int(h * rng.uniform(0.38, 0.52))
  sky_top = np.array([rng.integers(150, 210), rng.integers(175, 220), rng.integers(200, 245)], dtype=np.float32)
  sky_bot = np.array([rng.integers(190, 230), rng.integers(200, 235), rng.integers(210, 245)], dtype=np.float32)
  for y in range(horizon):
    t = y / max(horizon, 1)
    img[y, :] = (sky_top * (1 - t) + sky_bot * t).astype(np.uint8)
  sand = np.array([rng.integers(168, 210), rng.integers(145, 185), rng.integers(95, 140)], dtype=np.uint8)
  img[horizon:, :] = sand
  # asphalt trapezoid
  road = np.array([
    [int(w * 0.18), h - 1],
    [int(w * 0.82), h - 1],
    [int(w * 0.56), horizon + 4],
    [int(w * 0.44), horizon + 4],
  ], dtype=np.int32)
  asphalt = (int(rng.integers(38, 62)), int(rng.integers(38, 62)), int(rng.integers(40, 64)))
  cv2.fillConvexPoly(img, road, asphalt)
  # lane markings
  for t in np.linspace(0.15, 0.95, 7):
    y = int(horizon + t * (h - horizon))
    x = w // 2
    thickness = max(1, int(2 + 6 * t))
    cv2.line(img, (x, y), (x, min(h - 1, y + int(10 + 18 * t))), (230, 230, 220), thickness)
  # distant buildings / dunes
  if rng.random() < 0.7:
    for _ in range(int(rng.integers(2, 6))):
      bw = int(rng.integers(20, 80))
      bh = int(rng.integers(12, 50))
      x = int(rng.integers(0, max(1, w - bw)))
      y = horizon - bh
      col = (int(rng.integers(120, 170)), int(rng.integers(110, 155)), int(rng.integers(90, 130)))
      cv2.rectangle(img, (x, y), (x + bw, horizon), col, -1)
  noise = rng.normal(0, 4.0, img.shape)
  return np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)


def load_background(paths: list[Path], w: int, h: int, rng: np.random.Generator) -> np.ndarray:
  if paths and rng.random() < 0.72:
    p = paths[int(rng.integers(0, len(paths)))]
    bgr = cv2.imread(str(p), cv2.IMREAD_COLOR)
    if bgr is not None:
      rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
      ih, iw = rgb.shape[:2]
      scale = max(w / iw, h / ih)
      nw, nh = max(w, int(iw * scale)), max(h, int(ih * scale))
      rgb = cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_AREA)
      x0 = int(rng.integers(0, max(1, nw - w + 1)))
      y0 = int(rng.integers(0, max(1, nh - h + 1)))
      return rgb[y0:y0 + h, x0:x0 + w].copy()
  return procedural_background(w, h, rng)


def _paste_rgba(canvas: np.ndarray, rgba: np.ndarray, x: int, y: int) -> tuple[int, int, int, int] | None:
  h, w = canvas.shape[:2]
  sh, sw = rgba.shape[:2]
  x1, y1 = max(0, x), max(0, y)
  x2, y2 = min(w, x + sw), min(h, y + sh)
  if x2 - x1 < 6 or y2 - y1 < 6:
    return None
  sx1, sy1 = x1 - x, y1 - y
  patch = rgba[sy1:sy1 + (y2 - y1), sx1:sx1 + (x2 - x1)]
  alpha = patch[:, :, 3:4].astype(np.float32) / 255.0
  canvas[y1:y2, x1:x2] = (patch[:, :, :3] * alpha + canvas[y1:y2, x1:x2] * (1.0 - alpha)).astype(np.uint8)
  # tight bbox from alpha
  ys, xs = np.where(patch[:, :, 3] > 20)
  if len(xs) == 0:
    return None
  return int(x1 + xs.min()), int(y1 + ys.min()), int(x1 + xs.max()), int(y1 + ys.max())


def _warp_sign(sign_rgba: Image.Image, rng: np.random.Generator) -> Image.Image:
  arr = np.array(sign_rgba)
  h, w = arr.shape[:2]
  # perspective jitter
  jitter = 0.12
  src = np.float32([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]])
  dst = src + rng.uniform(-jitter, jitter, src.shape).astype(np.float32) * np.array([[w, h]], dtype=np.float32)
  M = cv2.getPerspectiveTransform(src, dst)
  warped = cv2.warpPerspective(arr, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0, 0))
  # slight rotation
  angle = float(rng.uniform(-12, 12))
  R = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
  warped = cv2.warpAffine(warped, R, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0, 0))
  return Image.fromarray(warped, mode="RGBA")


def _draw_pole(canvas: np.ndarray, bbox: tuple[int, int, int, int], rng: np.random.Generator) -> None:
  x1, y1, x2, y2 = bbox
  cx = (x1 + x2) // 2
  pole_w = max(2, (x2 - x1) // 14)
  color = (int(rng.integers(70, 110)), int(rng.integers(70, 110)), int(rng.integers(72, 112)))
  cv2.rectangle(canvas, (cx - pole_w, y2 - 2), (cx + pole_w, canvas.shape[0] - 1), color, -1)


def apply_scene_augs(img: np.ndarray, rng: np.random.Generator) -> np.ndarray:
  out = img.astype(np.float32)
  h, w = out.shape[:2]
  # sand haze
  if rng.random() < 0.55:
    haze = float(rng.uniform(0.08, 0.38))
    sand = np.array([214, 196, 150], dtype=np.float32)
    out = out * (1.0 - haze) + sand * haze
  # night
  if rng.random() < 0.28:
    out *= float(rng.uniform(0.18, 0.42))
    # warm headlight pool
    yy, xx = np.ogrid[:h, :w]
    cy, cx = h * 0.72, w * 0.5
    blob = np.exp(-(((yy - cy) / (h * 0.45)) ** 2 + ((xx - cx) / (w * 0.40)) ** 2))
    out += blob[..., None] * rng.uniform(25, 70)
  # glare
  if rng.random() < 0.40:
    yy, xx = np.ogrid[:h, :w]
    gx, gy = rng.uniform(0, w), rng.uniform(0, h * 0.5)
    rad = rng.uniform(w * 0.12, w * 0.35)
    glare = np.exp(-(((xx - gx) ** 2 + (yy - gy) ** 2) / (2 * rad * rad)))
    out += glare[..., None] * rng.uniform(40, 110)
  # blur
  if rng.random() < 0.45:
    k = int(rng.choice([3, 5, 7]))
    out = cv2.GaussianBlur(out, (k, k), 0)
  # motion blur
  if rng.random() < 0.22:
    k = int(rng.choice([5, 7, 9]))
    kernel = np.zeros((k, k), dtype=np.float32)
    kernel[k // 2, :] = 1.0 / k
    out = cv2.filter2D(out, -1, kernel)
  # occlusion rectangles (vehicles / poles / dirt)
  if rng.random() < 0.35:
    for _ in range(int(rng.integers(1, 3))):
      ow, oh = int(rng.integers(12, w // 6)), int(rng.integers(12, h // 6))
      ox, oy = int(rng.integers(0, max(1, w - ow))), int(rng.integers(0, max(1, h - oh)))
      col = rng.integers(20, 90, size=(3,))
      out[oy:oy + oh, ox:ox + ow] = col
  noise = rng.normal(0, rng.uniform(2.0, 8.0), out.shape)
  return np.clip(out + noise, 0, 255).astype(np.uint8)


def _yolo_line(cls_id: int, box: tuple[int, int, int, int], w: int, h: int) -> str:
  x1, y1, x2, y2 = box
  cx = ((x1 + x2) / 2.0) / w
  cy = ((y1 + y2) / 2.0) / h
  bw = (x2 - x1) / w
  bh = (y2 - y1) / h
  return f"{cls_id} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}"


def arts_prefix(path: Path) -> str:
  return path.stem.rsplit("-", 1)[0]


def list_arts(arts_dir: Path | None) -> tuple[list[tuple[Path, UAESignClass]], list[Path]]:
  mapped: list[tuple[Path, UAESignClass]] = []
  negatives: list[Path] = []
  if arts_dir is None or not arts_dir.exists():
    return mapped, negatives
  for p in sorted(arts_dir.rglob("*")):
    if p.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
      continue
    prefix = arts_prefix(p)
    if prefix in ARTS_CLASS_MAP:
      mapped.append((p, ARTS_CLASS_MAP[prefix]))
    else:
      negatives.append(p)
  return mapped, negatives


def arts_rgba(path: Path, side: int) -> np.ndarray | None:
  bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
  if bgr is None:
    return None
  rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
  rgb = cv2.resize(rgb, (side, side), interpolation=cv2.INTER_AREA)
  # Treat near-black studio backdrop as transparent; keep the sign face.
  gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
  alpha = np.where(gray < 18, 0, 255).astype(np.uint8)
  # If the crop is a full outdoor photo, keep everything opaque.
  if float((alpha == 0).mean()) < 0.08:
    alpha[:] = 255
  return np.dstack([rgb, alpha])


def compose_scene(
  rng: np.random.Generator,
  backgrounds: list[Path],
  width: int,
  height: int,
  max_signs: int = 3,
  negative: bool = False,
  distractor: bool = False,
  arts_mapped: list[tuple[Path, UAESignClass]] | None = None,
) -> tuple[np.ndarray, list[tuple[int, tuple[int, int, int, int]]]]:
  canvas = load_background(backgrounds, width, height, rng)
  labels: list[tuple[int, tuple[int, int, int, int]]] = []
  n = 0 if negative else int(rng.integers(1, max_signs + 1))
  occupied: list[tuple[int, int, int, int]] = []

  def overlaps(box, others) -> bool:
    x1, y1, x2, y2 = box
    for a, b, c, d in others:
      ix1, iy1, ix2, iy2 = max(x1, a), max(y1, b), min(x2, c), min(y2, d)
      if ix2 > ix1 and iy2 > iy1:
        inter = (ix2 - ix1) * (iy2 - iy1)
        if inter > 0.25 * (x2 - x1) * (y2 - y1):
          return True
    return False

  for _ in range(n):
    sign = UAE_SIGN_CLASSES[int(rng.integers(0, len(UAE_SIGN_CLASSES)))]
    # Include distant signs as well as close ones.
    side = int(rng.integers(22, 132))
    arr = None
    if arts_mapped and rng.random() < 0.28:
      candidates = [p for p, cls in arts_mapped if cls == sign]
      if candidates:
        arr = arts_rgba(candidates[int(rng.integers(0, len(candidates)))], side)
        if arr is not None:
          arr = np.array(_warp_sign(Image.fromarray(arr, mode="RGBA"), rng))
    if arr is None:
      rgba = _warp_sign(render_sign(sign, size=max(96, side * 2), rng=rng).resize((side, side), Image.Resampling.LANCZOS), rng)
      arr = np.array(rgba)
    placed = False
    for _try in range(12):
      x = int(rng.integers(4, max(5, width - side - 4)))
      y = int(rng.integers(4, max(5, int(height * 0.62) - side)))
      box_try = (x, y, x + side, y + side)
      if not overlaps(box_try, occupied):
        bbox = _paste_rgba(canvas, arr, x, y)
        if bbox is None:
          continue
        _draw_pole(canvas, bbox, rng)
        labels.append((SIGN_TO_CLASS_ID[sign], bbox))
        occupied.append(bbox)
        placed = True
        break
    if not placed:
      continue

  if distractor or (negative and rng.random() < 0.8):
    kind = str(rng.choice(["eu_speed", "us_speed", "eu_stop", "red_circle", "uae_unmapped"]))
    side = int(rng.integers(36, 100))
    rgba = render_non_uae_distractor(kind, size=side, rng=rng)
    arr = np.array(rgba)
    x = int(rng.integers(4, max(5, width - side - 4)))
    y = int(rng.integers(4, max(5, int(height * 0.62) - side)))
    bbox = _paste_rgba(canvas, arr, x, y)
    if bbox is not None:
      _draw_pole(canvas, bbox, rng)

  canvas = apply_scene_augs(canvas, rng)
  return canvas, labels


def write_split(out_dir: Path, split: str, n: int, rng: np.random.Generator, backgrounds: list[Path],
                width: int, height: int, neg_frac: float = 0.12,
                arts_mapped: list[tuple[Path, UAESignClass]] | None = None) -> int:
  img_dir = out_dir / "images" / split
  lbl_dir = out_dir / "labels" / split
  img_dir.mkdir(parents=True, exist_ok=True)
  lbl_dir.mkdir(parents=True, exist_ok=True)
  written = 0
  for i in range(n):
    negative = rng.random() < neg_frac
    distractor = (not negative) and rng.random() < 0.18
    img, labels = compose_scene(
      rng, backgrounds, width, height, negative=negative, distractor=distractor, arts_mapped=arts_mapped,
    )
    name = f"{split}_{i:05d}"
    Image.fromarray(img).save(img_dir / f"{name}.jpg", quality=88)
    lines = [_yolo_line(cid, box, width, height) for cid, box in labels]
    (lbl_dir / f"{name}.txt").write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    written += 1
  return written


def _sign_bbox_from_image(rgb: np.ndarray) -> tuple[int, int, int, int]:
  """Estimate a tight box around a close-up ArTS sign crop."""
  h, w = rgb.shape[:2]
  gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
  mask = gray > 18
  if mask.mean() < 0.15:
    return int(0.05 * w), int(0.05 * h), int(0.95 * w), int(0.95 * h)
  ys, xs = np.where(mask)
  pad = 2
  return max(0, int(xs.min()) - pad), max(0, int(ys.min()) - pad), min(w - 1, int(xs.max()) + pad), min(h - 1, int(ys.max()) + pad)


def _write_arts_heldout(out_dir: Path, held: list[tuple[Path, UAESignClass]], negatives: list[Path]) -> None:
  real_img = out_dir / "real" / "images"
  real_lbl = out_dir / "real" / "labels"
  neg_img = out_dir / "negatives"
  real_img.mkdir(parents=True, exist_ok=True)
  real_lbl.mkdir(parents=True, exist_ok=True)
  neg_img.mkdir(parents=True, exist_ok=True)
  for i, (path, sign) in enumerate(held):
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None:
      continue
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    h, w = rgb.shape[:2]
    box = _sign_bbox_from_image(rgb)
    name = f"arts_{i:04d}"
    Image.fromarray(rgb).save(real_img / f"{name}.jpg", quality=90)
    (real_lbl / f"{name}.txt").write_text(_yolo_line(SIGN_TO_CLASS_ID[sign], box, w, h) + "\n", encoding="utf-8")
  for i, path in enumerate(negatives):
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None:
      continue
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    Image.fromarray(rgb).save(neg_img / f"arts_neg_{i:04d}.jpg", quality=90)


def build_dataset(
  out_dir: Path,
  train_n: int = 1600,
  val_n: int = 320,
  width: int = 640,
  height: int = 360,
  seed: int = 42,
  backgrounds_dir: Path | None = None,
  arts_dir: Path | None = None,
) -> dict:
  out_dir.mkdir(parents=True, exist_ok=True)
  rng = np.random.default_rng(seed)
  backgrounds = _list_images(backgrounds_dir)
  arts_mapped, arts_neg = list_arts(arts_dir)
  # Hold out ~40% of mapped ArTS photos for real-image evaluation; train on the rest.
  rng.shuffle(arts_mapped)
  n_hold = max(1, int(0.4 * len(arts_mapped))) if arts_mapped else 0
  arts_hold = arts_mapped[:n_hold]
  arts_train = arts_mapped[n_hold:]
  n_train = write_split(out_dir, "train", train_n, rng, backgrounds, width, height, arts_mapped=arts_train)
  n_val = write_split(out_dir, "val", val_n, rng, backgrounds, width, height, arts_mapped=arts_train)
  _write_arts_heldout(out_dir, arts_hold, arts_neg)
  names = [c.value for c in UAE_SIGN_CLASSES]
  yaml = (
    f"path: {out_dir.resolve()}\n"
    f"train: images/train\n"
    f"val: images/val\n"
    f"nc: {len(names)}\n"
    f"names: {json.dumps(names)}\n"
  )
  (out_dir / "data.yaml").write_text(yaml, encoding="utf-8")
  meta = {
    "licence": "MIT (synthetic composites). Background photos retain their original Wikimedia licences; see UAE_SIGNS_REPORT.md.",
    "train_images": n_train,
    "val_images": n_val,
    "width": width,
    "height": height,
    "classes": names,
    "background_photos": len(backgrounds),
    "arts_train_crops": len(arts_train),
    "arts_heldout": len(arts_hold),
    "arts_negatives": len(arts_neg),
    "seed": seed,
  }
  (out_dir / "metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
  return meta


def main() -> None:
  ap = argparse.ArgumentParser()
  ap.add_argument("--out-dir", type=Path, default=Path("data/uae_signs_detect"))
  ap.add_argument("--train-n", type=int, default=1600)
  ap.add_argument("--val-n", type=int, default=320)
  ap.add_argument("--width", type=int, default=640)
  ap.add_argument("--height", type=int, default=360)
  ap.add_argument("--seed", type=int, default=42)
  ap.add_argument("--backgrounds", type=Path, default=None)
  ap.add_argument("--arts-dir", type=Path, default=None)
  args = ap.parse_args()
  meta = build_dataset(
    args.out_dir, args.train_n, args.val_n, args.width, args.height, args.seed, args.backgrounds, args.arts_dir,
  )
  print(json.dumps(meta, indent=2))


if __name__ == "__main__":
  main()
