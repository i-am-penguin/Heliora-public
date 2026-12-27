#!/usr/bin/env python3
"""Evaluate YOLOX-Nano ONNX models on a COCO-format real or official val set."""
from __future__ import annotations

import argparse
import json
import os

import numpy as np

from openpilot.system.heliora_multicam.detector import YoloxNanoDetector

COCO_TO_NAME = {
  1: "pedestrian",
  2: "motorcycle",
  3: "vehicle",
  4: "motorcycle",
  6: "vehicle",
  8: "vehicle",
}


def iou(a, b) -> float:
  ax1, ay1, ax2, ay2 = a
  bx1, by1, bx2, by2 = b
  ix1, iy1 = max(ax1, bx1), max(ay1, by1)
  ix2, iy2 = min(ax2, bx2), min(ay2, by2)
  inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
  area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
  area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
  return inter / max(area_a + area_b - inter, 1e-6)


def evaluate(onnx: str, data: str, conf: float) -> dict:
  import cv2
  with open(os.path.join(data, "val.json")) as f:
    coco = json.load(f)
  by_img = {}
  for a in coco["annotations"]:
    name = COCO_TO_NAME.get(a["category_id"])
    if name is None:
      continue
    x, y, w, h = a["bbox"]
    by_img.setdefault(a["image_id"], []).append((x, y, x + w, y + h, name))
  det = YoloxNanoDetector(onnx, conf_thr=conf)
  tp = fp = fn = 0
  per = {k: {"tp": 0, "fn": 0, "fp": 0} for k in ("vehicle", "motorcycle", "pedestrian")}
  img_dir = os.path.join(data, "images")
  for im in coco["images"]:
    img = cv2.imread(os.path.join(img_dir, im["file_name"]))
    preds = det.detect(img, cam_id=4)
    gts = by_img.get(im["id"], [])
    matched = set()
    for pr in preds:
      pb = (pr.x1, pr.y1, pr.x2, pr.y2)
      best_i, best = -1, 0.0
      for i, gt in enumerate(gts):
        if i in matched:
          continue
        v = iou(pb, gt[:4])
        if v > best:
          best, best_i = v, i
      if best >= 0.5 and best_i >= 0:
        tp += 1
        matched.add(best_i)
        per[gts[best_i][4]]["tp"] += 1
      else:
        fp += 1
        if pr.cls_name in per:
          per[pr.cls_name]["fp"] += 1
    for i, gt in enumerate(gts):
      if i not in matched:
        fn += 1
        per[gt[4]]["fn"] += 1
  return {
    "onnx": det.onnx_path,
    "images": len(coco["images"]),
    "gt_boxes": tp + fn,
    "tp": tp, "fp": fp, "fn": fn,
    "precision": round(tp / max(tp + fp, 1), 4),
    "recall": round(tp / max(tp + fn, 1), 4),
    "per_class_recall": {k: round(v["tp"] / max(v["tp"] + v["fn"], 1), 4) for k, v in per.items()},
    "per_class_precision": {k: round(v["tp"] / max(v["tp"] + v["fp"], 1), 4) for k, v in per.items()},
  }


def main() -> int:
  p = argparse.ArgumentParser()
  p.add_argument("--data", required=True)
  p.add_argument("--onnx", action="append", required=True)
  p.add_argument("--conf", type=float, default=0.25)
  p.add_argument("--out", default="")
  args = p.parse_args()
  results = [evaluate(path, args.data, args.conf) for path in args.onnx]
  print(json.dumps(results, indent=2))
  if args.out:
    with open(args.out, "w") as f:
      json.dump(results, f, indent=2)
  return 0


if __name__ == "__main__":
  raise SystemExit(main())
