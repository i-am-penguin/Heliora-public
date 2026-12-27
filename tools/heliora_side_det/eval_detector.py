#!/usr/bin/env python3
"""Evaluate the side detector on the rendered Tesla-rig val split (IoU 0.5)."""
from __future__ import annotations

import argparse
import json
import os

import numpy as np

from openpilot.system.heliora_multicam.detector import YoloxNanoDetector

COCO_TO_NAME = {1: "pedestrian", 3: "vehicle", 4: "motorcycle"}


def iou(a, b) -> float:
  ax1, ay1, ax2, ay2 = a
  bx1, by1, bx2, by2 = b
  ix1, iy1 = max(ax1, bx1), max(ay1, by1)
  ix2, iy2 = min(ax2, bx2), min(ay2, by2)
  inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
  area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
  area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
  return inter / max(area_a + area_b - inter, 1e-6)


def main() -> int:
  p = argparse.ArgumentParser()
  p.add_argument("--data", default="/tmp/heliora_side_det_data")
  p.add_argument("--onnx", default=None)
  p.add_argument("--conf", type=float, default=0.25)
  args = p.parse_args()

  import cv2
  with open(os.path.join(args.data, "val.json")) as f:
    coco = json.load(f)
  by_img = {}
  for a in coco["annotations"]:
    x, y, w, h = a["bbox"]
    by_img.setdefault(a["image_id"], []).append((x, y, x + w, y + h, COCO_TO_NAME.get(a["category_id"], "vehicle")))

  det = YoloxNanoDetector(args.onnx, conf_thr=args.conf)
  tp = fp = fn = 0
  lat = []
  per_cls = {k: {"tp": 0, "fn": 0} for k in ("vehicle", "motorcycle", "pedestrian")}
  for im in coco["images"]:
    img = cv2.imread(os.path.join(args.data, "images", im["file_name"]))
    preds = det.detect(img, cam_id=4)
    lat.append(det.last_latency_ms)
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
        per_cls[gts[best_i][4]]["tp"] += 1
      else:
        fp += 1
    for i, gt in enumerate(gts):
      if i not in matched:
        fn += 1
        per_cls[gt[4]]["fn"] += 1

  prec = tp / max(tp + fp, 1)
  rec = tp / max(tp + fn, 1)
  print(json.dumps({
    "onnx": det.onnx_path,
    "available": det.available,
    "images": len(coco["images"]),
    "tp": tp, "fp": fp, "fn": fn,
    "precision": round(prec, 4),
    "recall": round(rec, 4),
    "mean_latency_ms": round(float(np.mean(lat) if lat else 0.0), 3),
    "per_class_recall": {k: round(v["tp"] / max(v["tp"] + v["fn"], 1), 4) for k, v in per_cls.items()},
  }, indent=2))
  return 0


if __name__ == "__main__":
  raise SystemExit(main())
