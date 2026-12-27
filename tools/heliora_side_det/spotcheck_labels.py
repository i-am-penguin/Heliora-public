#!/usr/bin/env python3
"""
Spot-check teacher labels on the real eval set.

Drops boxes that fail simple geometric sanity checks, then writes a reviewed
COCO file. A human (or this script's overlay review) can reject remaining
false positives by listing image/box ids.
"""
from __future__ import annotations

import argparse
import json
import os


def sane(ann: dict, im: dict) -> tuple[bool, str]:
  x, y, w, h = ann["bbox"]
  if w < 10 or h < 10:
    return False, "tiny"
  if w * h > 0.50 * im["width"] * im["height"]:
    return False, "huge"
  if x < -2 or y < -2 or x + w > im["width"] + 2 or y + h > im["height"] + 2:
    return False, "oob"
  aspect = w / max(h, 1e-3)
  cid = ann["category_id"]
  if cid == 1 and aspect > 1.6:
    return False, "person_aspect"
  if cid == 3 and (aspect > 6.0 or aspect < 0.25):
    return False, "vehicle_aspect"
  if ann.get("score", 1.0) < 0.30:
    return False, "low_score"
  # Ego-body false positives on repeater edges
  cam = str(im.get("camera", ""))
  if cam.endswith("repeater"):
    if (x <= 6 or x + w >= im["width"] - 6) and h > 0.35 * im["height"] and w < 0.18 * im["width"]:
      return False, "ego_body"
  return True, "ok"


def main() -> int:
  p = argparse.ArgumentParser()
  p.add_argument("--data", default="/tmp/real_eval/dataset")
  p.add_argument("--reject", default="", help="Optional JSON list of annotation ids to drop after visual review")
  args = p.parse_args()

  with open(os.path.join(args.data, "teacher_raw.json")) as f:
    coco = json.load(f)
  images = {im["id"]: im for im in coco["images"]}
  reject = set()
  if args.reject and os.path.isfile(args.reject):
    reject = set(json.load(open(args.reject)))

  kept, dropped = [], []
  for ann in coco["annotations"]:
    ok, reason = sane(ann, images[ann["image_id"]])
    if ann["id"] in reject:
      ok, reason = False, "manual_reject"
    (kept if ok else dropped).append({**ann, "drop_reason": None if ok else reason})

  reviewed = dict(coco)
  reviewed["annotations"] = [{k: v for k, v in a.items() if k != "drop_reason"} for a in kept]
  reviewed["spotcheck"] = {
    "kept": len(kept),
    "dropped": len(dropped),
    "drop_reasons": {},
  }
  for d in dropped:
    reviewed["spotcheck"]["drop_reasons"][d["drop_reason"]] = reviewed["spotcheck"]["drop_reasons"].get(d["drop_reason"], 0) + 1

  out = os.path.join(args.data, "val.json")
  with open(out, "w") as f:
    json.dump(reviewed, f)
  print(json.dumps(reviewed["spotcheck"], indent=2))
  print("wrote", out)
  return 0


if __name__ == "__main__":
  raise SystemExit(main())
