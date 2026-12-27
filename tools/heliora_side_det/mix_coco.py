#!/usr/bin/env python3
"""Mix a rendered Tesla-rig COCO set with a licensed COCO subset for fine-tuning."""
from __future__ import annotations

import argparse
import json
import os
import shutil

KEEP = {1: 1, 2: 4, 3: 3, 4: 4, 6: 3, 8: 3}  # person, bicycle, car, motorcycle, bus, truck


def load(path):
  with open(path) as f:
    return json.load(f)


def main() -> int:
  p = argparse.ArgumentParser()
  p.add_argument("--sim", required=True, help="Rendered dataset dir with train.json/images")
  p.add_argument("--coco-ann", default="/tmp/coco/annotations/instances_train2017.json")
  p.add_argument("--coco-images", default="/tmp/coco/train2017")
  p.add_argument("--out", required=True)
  p.add_argument("--max-coco", type=int, default=280)
  args = p.parse_args()

  sim = load(os.path.join(args.sim, "train.json"))
  coco = load(args.coco_ann)
  img_out = os.path.join(args.out, "images")
  os.makedirs(img_out, exist_ok=True)

  images, annotations = [], []
  next_img, next_ann = 1, 1
  for im in sim["images"]:
    src = os.path.join(args.sim, "images", im["file_name"])
    dst_name = f"sim_{im['file_name']}"
    shutil.copy2(src, os.path.join(img_out, dst_name))
    images.append({**im, "id": next_img, "file_name": dst_name, "source": "sim"})
    for a in sim["annotations"]:
      if a["image_id"] != im["id"]:
        continue
      annotations.append({**a, "id": next_ann, "image_id": next_img})
      next_ann += 1
    next_img += 1

  coco_imgs = {im["id"]: im for im in coco["images"]}
  used = 0
  anns_by = {}
  for a in coco["annotations"]:
    if a["category_id"] in KEEP:
      anns_by.setdefault(a["image_id"], []).append(a)
  for iid, anns in anns_by.items():
    if used >= args.max_coco:
      break
    im = coco_imgs.get(iid)
    if im is None:
      continue
    src = os.path.join(args.coco_images, im["file_name"])
    if not os.path.isfile(src):
      continue
    dst_name = f"coco_{im['file_name']}"
    shutil.copy2(src, os.path.join(img_out, dst_name))
    images.append({
      "id": next_img, "file_name": dst_name, "width": im["width"], "height": im["height"], "source": "coco",
    })
    for a in anns:
      x, y, w, h = a["bbox"]
      annotations.append({
        "id": next_ann, "image_id": next_img, "category_id": KEEP[a["category_id"]],
        "bbox": [x, y, w, h], "area": a.get("area", w * h), "iscrowd": a.get("iscrowd", 0),
      })
      next_ann += 1
    next_img += 1
    used += 1

  cats = [{"id": 1, "name": "person"}, {"id": 3, "name": "car"}, {"id": 4, "name": "motorcycle"}]
  os.makedirs(args.out, exist_ok=True)
  with open(os.path.join(args.out, "train.json"), "w") as f:
    json.dump({"images": images, "annotations": annotations, "categories": cats}, f)
  # reuse sim val if present
  sim_val = os.path.join(args.sim, "val.json")
  if os.path.isfile(sim_val):
    shutil.copy2(sim_val, os.path.join(args.out, "val.json"))
    val = load(sim_val)
    for im in val["images"]:
      src = os.path.join(args.sim, "images", im["file_name"])
      if os.path.isfile(src):
        shutil.copy2(src, os.path.join(img_out, im["file_name"]))
  print(f"mixed {len(images)} train images, {len(annotations)} boxes, coco={used} -> {args.out}")
  return 0


if __name__ == "__main__":
  raise SystemExit(main())
