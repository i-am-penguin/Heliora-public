#!/usr/bin/env python3
"""Re-filter an existing teacher_raw.json without re-running OWLv2."""
from __future__ import annotations

import argparse
import json
import os

from tools.heliora_side_det.spotcheck_labels import sane
from tools.heliora_side_det.teacher import TeacherBox, nms_teacher


def main() -> int:
  p = argparse.ArgumentParser()
  p.add_argument("--data", default="/tmp/real_eval/dataset")
  args = p.parse_args()
  raw = json.load(open(os.path.join(args.data, "teacher_raw.json")))
  images = {im["id"]: im for im in raw["images"]}
  by = {}
  for a in raw["annotations"]:
    by.setdefault(a["image_id"], []).append(a)

  kept = []
  ann_id = 1
  dropped = 0
  for im in raw["images"]:
    boxes = []
    for a in by.get(im["id"], []):
      ok, _ = sane(a, im)
      if not ok:
        dropped += 1
        continue
      x, y, w, h = a["bbox"]
      boxes.append(TeacherBox(x, y, x + w, y + h, float(a.get("score", 0.3)),
                              {1: "pedestrian", 3: "vehicle", 4: "motorcycle"}[a["category_id"]],
                              a.get("query", "")))
    for b in nms_teacher(boxes, 0.40):
      kept.append({
        "id": ann_id, "image_id": im["id"],
        "category_id": { "pedestrian": 1, "vehicle": 3, "motorcycle": 4}[b.cls_name],
        "bbox": [b.x1, b.y1, b.x2 - b.x1, b.y2 - b.y1],
        "area": (b.x2 - b.x1) * (b.y2 - b.y1), "iscrowd": 0, "score": b.score, "query": b.query,
      })
      ann_id += 1

  out = dict(raw)
  out["annotations"] = kept
  out["spotcheck"] = {"kept": len(kept), "dropped_pre_nms": dropped, "images": len(raw["images"])}
  path = os.path.join(args.data, "val.json")
  json.dump(out, open(path, "w"))
  print(json.dumps(out["spotcheck"], indent=2))
  print("images with boxes", len({a["image_id"] for a in kept}))
  return 0


if __name__ == "__main__":
  raise SystemExit(main())
