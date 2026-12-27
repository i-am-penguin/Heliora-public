#!/usr/bin/env python3
"""Generate a COCO-format Tesla-rig detection dataset from the CPU renderer."""
from __future__ import annotations

import argparse
import json
import os

import numpy as np

from tools.heliora_side_det.render import SIDE_CAMERAS, random_scene, render_rig

# Keep COCO ids so a YOLOX-Nano head fine-tune stays compatible with the pretrained 80-class head.
CLS_TO_COCO = {"pedestrian": 1, "motorcycle": 4, "vehicle": 3}  # person, motorcycle, car (1-indexed COCO)


def main() -> int:
  p = argparse.ArgumentParser()
  p.add_argument("--out", default="/tmp/heliora_side_det_data")
  p.add_argument("--n-scenes", type=int, default=240)
  p.add_argument("--seed", type=int, default=7)
  p.add_argument("--val-frac", type=float, default=0.15)
  args = p.parse_args()

  rng = np.random.default_rng(args.seed)
  img_dir = os.path.join(args.out, "images")
  os.makedirs(img_dir, exist_ok=True)

  images = []
  annotations = []
  ann_id = 1
  img_id = 1
  try:
    import cv2
  except ImportError:
    cv2 = None

  for scene_i in range(args.n_scenes):
    actors, weather = random_scene(rng)
    views = render_rig(actors, rng, weather)
    for cid in SIDE_CAMERAS:
      view = views[cid]
      fname = f"s{scene_i:04d}_{cid.name.lower()}.jpg"
      path = os.path.join(img_dir, fname)
      if cv2 is not None:
        cv2.imwrite(path, view.image)
      else:
        # PPM fallback
        path = path.replace(".jpg", ".ppm")
        fname = os.path.basename(path)
        h, w = view.image.shape[:2]
        with open(path, "wb") as f:
          f.write(f"P6\n{w} {h}\n255\n".encode())
          f.write(view.image[:, :, ::-1].tobytes())
      h, w = view.image.shape[:2]
      images.append({"id": img_id, "file_name": fname, "width": w, "height": h, "scene": scene_i})
      for x1, y1, x2, y2, cls in view.boxes:
        bw, bh = max(1.0, x2 - x1), max(1.0, y2 - y1)
        annotations.append({
          "id": ann_id,
          "image_id": img_id,
          "category_id": CLS_TO_COCO[cls],
          "bbox": [float(x1), float(y1), float(bw), float(bh)],
          "area": float(bw * bh),
          "iscrowd": 0,
        })
        ann_id += 1
      img_id += 1

  n_val = max(1, int(len(images) * args.val_frac))
  val_ids = set(im["id"] for im in images[-n_val:])
  cats = [
    {"id": 1, "name": "person"},
    {"id": 3, "name": "car"},
    {"id": 4, "name": "motorcycle"},
  ]
  def dump(split_ids, name):
    ims = [im for im in images if im["id"] in split_ids]
    anns = [a for a in annotations if a["image_id"] in split_ids]
    with open(os.path.join(args.out, f"{name}.json"), "w") as f:
      json.dump({"images": ims, "annotations": anns, "categories": cats}, f)

  dump(set(im["id"] for im in images) - val_ids, "train")
  dump(val_ids, "val")
  print(f"wrote {len(images)} images, {len(annotations)} boxes -> {args.out}")
  return 0


if __name__ == "__main__":
  raise SystemExit(main())
