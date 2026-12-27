#!/usr/bin/env python3
"""
Build a real-image evaluation set from public TeslaCam clips.

Frames are for evaluation only. They are never written into deployed training.
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np

from tools.heliora_side_det.teacher import CLS_TO_COCO, Owlv2Teacher

SIDE_CAMS = ("left_repeater", "right_repeater", "left_pillar", "right_pillar", "back")


def extract_frames(video_root: str, out_dir: str, per_video: int = 8) -> list[dict]:
  import cv2
  os.makedirs(out_dir, exist_ok=True)
  images = []
  img_id = 1
  for clip in sorted(os.listdir(video_root)):
    clip_dir = os.path.join(video_root, clip)
    if not os.path.isdir(clip_dir):
      continue
    for cam in SIDE_CAMS:
      path = os.path.join(clip_dir, f"{cam}.mp4")
      if not os.path.isfile(path):
        continue
      cap = cv2.VideoCapture(path)
      total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
      idxs = [int(total * (i + 1) / (per_video + 1)) for i in range(per_video)] if total > per_video else list(range(total))
      want = set(idxs)
      fi = 0
      while True:
        ok, frame = cap.read()
        if not ok:
          break
        if fi in want:
          fname = f"{clip}_{cam}_{fi:04d}.jpg"
          cv2.imwrite(os.path.join(out_dir, fname), frame)
          h, w = frame.shape[:2]
          images.append({
            "id": img_id, "file_name": fname, "width": w, "height": h,
            "camera": cam, "clip": clip, "source": "cfahlgren1/tesla-fsd-drive-5min",
            "license": "CC BY 4.0 (eval only; not used for deployed training)",
          })
          img_id += 1
        fi += 1
      cap.release()
  return images


def label_images(image_dir: str, images: list[dict], teacher: Owlv2Teacher) -> list[dict]:
  import cv2
  anns = []
  ann_id = 1
  for im in images:
    bgr = cv2.imread(os.path.join(image_dir, im["file_name"]))
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    for box in teacher.detect(rgb):
      anns.append({
        "id": ann_id,
        "image_id": im["id"],
        "category_id": CLS_TO_COCO[box.cls_name],
        "bbox": [box.x1, box.y1, box.x2 - box.x1, box.y2 - box.y1],
        "area": (box.x2 - box.x1) * (box.y2 - box.y1),
        "iscrowd": 0,
        "score": box.score,
        "query": box.query,
      })
      ann_id += 1
    print(f"labelled {im['file_name']} boxes={sum(1 for a in anns if a['image_id']==im['id'])}")
  return anns


def write_overlays(image_dir: str, coco: dict, out_dir: str, limit: int = 16) -> None:
  import cv2
  os.makedirs(out_dir, exist_ok=True)
  by = {}
  for a in coco["annotations"]:
    by.setdefault(a["image_id"], []).append(a)
  names = {1: "ped", 3: "veh", 4: "moto"}
  for im in coco["images"][:limit]:
    img = cv2.imread(os.path.join(image_dir, im["file_name"]))
    for a in by.get(im["id"], []):
      x, y, w, h = a["bbox"]
      p1, p2 = (int(x), int(y)), (int(x + w), int(y + h))
      cv2.rectangle(img, p1, p2, (0, 220, 255), 2)
      cv2.putText(img, f"{names.get(a['category_id'], '?')} {a.get('score', 0):.2f}",
                  (p1[0], max(12, p1[1] - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 220, 255), 1)
    cv2.imwrite(os.path.join(out_dir, im["file_name"]), img)


def main() -> int:
  p = argparse.ArgumentParser()
  p.add_argument("--videos", default="/tmp/real_eval/hf/videos")
  p.add_argument("--out", default="/tmp/real_eval/dataset")
  p.add_argument("--teacher-dir", default="/tmp/owlv2")
  p.add_argument("--per-video", type=int, default=8)
  p.add_argument("--score-thr", type=float, default=0.30)
  args = p.parse_args()

  img_dir = os.path.join(args.out, "images")
  images = extract_frames(args.videos, img_dir, args.per_video)
  teacher = Owlv2Teacher(args.teacher_dir, score_thr=args.score_thr)
  anns = label_images(img_dir, images, teacher)
  coco = {
    "images": images,
    "annotations": anns,
    "categories": [{"id": 1, "name": "person"}, {"id": 3, "name": "car"}, {"id": 4, "name": "motorcycle"}],
    "info": {"purpose": "eval_only", "teacher": "google/owlv2-base-patch16-ensemble", "license_note": "public TeslaCam CC BY 4.0; not used to train deployed weights"},
  }
  os.makedirs(args.out, exist_ok=True)
  with open(os.path.join(args.out, "teacher_raw.json"), "w") as f:
    json.dump(coco, f)
  write_overlays(img_dir, coco, os.path.join(args.out, "overlays"))
  print(f"wrote {len(images)} images, {len(anns)} teacher boxes -> {args.out}")
  return 0


if __name__ == "__main__":
  raise SystemExit(main())
