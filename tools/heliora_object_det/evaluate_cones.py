#!/usr/bin/env python3
"""How far away the cone detector sees cones, and how well it places them, on PandaSet drives with measured positions.

Runs the car's own code on what a comma four would see, like evaluate.py. Nothing is trained, so every drive is a test.

  python tools/heliora_object_det/evaluate_cones.py --data ~/objdet/data     (the folder that prepare_data.py wrote)
"""
from __future__ import annotations

import argparse
import itertools
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np

from openpilot.selfdrive.controls.lib.heliora_detector.cones import ConeNet
from openpilot.selfdrive.controls.lib.heliora_detector.geometry import RoadCamera
from openpilot.selfdrive.controls.lib.heliora_detector.views import VIEW_H, VIEW_W, cut_off, cut_view
from tools.heliora_object_det.evaluate import COMMA, COMMA_HEIGHT_M, RPY, SURE, VIEWS, comma_frame, in_path, nv12, spread
from tools.heliora_object_det.pandaset import CAMERA_HEIGHT_M, Scene

LABELS = {"Cones": "cones", "Pylons": "posts", "Temporary Construction Barriers": "barriers", "Road Barriers": "barriers"}
OTHER = ("Construction Signs", "Rolling Containers", "Signs")  # not looked for, but a box on them is not a box on nothing
BANDS = (5, 15, 30, 45, 60)
MARGIN_PX = 4.0  # the measured boxes of cones are loose, so a box counts when its middle is in them


def drive(job) -> list[dict]:
  folder, every = job
  cv2.setNumThreads(1)
  net, scene, rows = ConeNet(), Scene(folder), []
  camera, lower = RoadCamera(COMMA, RPY, CAMERA_HEIGHT_M), RoadCamera(COMMA, RPY, COMMA_HEIGHT_M)
  k = COMMA.focal_length / scene.focal

  def middle_in(box, b):
    x, y = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    return b[0] - MARGIN_PX < x < b[2] + MARGIN_PX and b[1] - MARGIN_PX < y < b[3] + MARGIN_PX

  for i in range(every // 2, len(scene), every):
    buf = nv12(comma_frame(scene.image(i), scene.focal, scene.cx, scene.cy))
    objects = []
    for o in scene.objects(i, (*LABELS, *OTHER)):
      b = o["box"]
      objects.append(o | {"box": tuple((v - c) * k + half for v, c, half in zip(b, (scene.cx, scene.cy) * 2,
                                                                              (COMMA.width / 2, COMMA.height / 2) * 2, strict=True))})
    for name, view in VIEWS.items():
      cut = cut_view(buf, view, camera.horizon, COMMA.focal_length)
      found = [replace(d, box=cut.to_frame(d.box)) for d in net.find(cut.image, view) if d.prob >= SURE and not cut_off(view, d.box)]
      x1, y1, x2, y2 = cut.to_frame((0, 0, VIEW_W, VIEW_H))
      for o in objects:
        b = o["box"]
        if o["label"] not in LABELS or o["hidden"] > 0.1 or o["cut"] or b[0] < x1 or b[1] < y1 or b[2] > x2 or b[3] > y2:
          continue
        row = {"scene": scene.name, "frame": i, "id": o["id"], "view": name, "kind": LABELS[o["label"]], "d": o["ahead"], "found": False}
        if match := next((f for f in found if middle_in(f.box, b)), None):
          down = COMMA.focal_length * (COMMA_HEIGHT_M - CAMERA_HEIGHT_M) / o["ahead"]
          m = match.box
          pos = lower.locate(replace(match, box=(m[0], m[1] + down, m[2], m[3] + down)))
          row |= {"found": True, "ahead": pos.ahead / o["ahead"] - 1.0, "side": pos.left + o["right"],
                  "ahead_std": pos.ahead_std / pos.ahead, "side_std": pos.left_std}
        rows.append(row)
      nothing = [f for f in found if not any(middle_in(f.box, o["box"]) for o in objects)]
      rows.append({"view": name, "looked": True, "nothing": len(nothing), "nothing_in_path": sum(in_path(camera.locate(f)) for f in nothing)})
  return rows


def main() -> None:
  p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  p.add_argument("--data", type=Path, required=True)
  p.add_argument("--every", type=int, default=4, help="frames of 0.1 s")
  p.add_argument("--workers", type=int, default=4)
  args = p.parse_args()
  folders = [f for f in sorted((args.data / "drives").iterdir()) if (f / "camera").is_dir()]
  with ProcessPoolExecutor(args.workers) as pool:
    rows = [r for part in pool.map(drive, [(f, args.every) for f in folders]) for r in part]
  for view in VIEWS:
    looks = [r for r in rows if r["view"] == view and "looked" in r]
    print(f"\n{view} view, {len(looks)} looks in {len(folders)} drives. Boxes on nothing per 1000 looks: " +
          f"{1000 * sum(r['nothing'] for r in looks) / len(looks):.0f}, in our path {1000 * sum(r['nothing_in_path'] for r in looks) / len(looks):.0f}")
    for kind in dict.fromkeys(LABELS.values()):
      for a, b in itertools.pairwise(BANDS):
        g = [r for r in rows if r.get("kind") == kind and r["view"] == view and a <= r["d"] < b]
        f = [r for r in g if r["found"]]
        if len(g) < 10:
          continue
        line = f"  {kind:<9}{a:>3}-{b} m  found {100 * len(f) / len(g):3.0f}% of {len(g)}"
        if len(f) > 9:
          e, s = np.array([r["ahead"] for r in f]), np.array([r["side"] for r in f])
          line += (f"   distance {100 * np.median(e):+.0f} ± {100 * spread(e):.0f}% (expected {100 * np.mean([r['ahead_std'] for r in f]):.0f}%)" +
                   f"   side {np.median(s):+.2f} ± {spread(s):.2f} m (expected {np.mean([r['side_std'] for r in f]):.2f})")
        print(line)
  tracks: dict = {}
  for r in rows:
    if r.get("kind") == "cones":
      tracks.setdefault((r["scene"], r["id"]), []).append(r)
  close = [t for t in tracks.values() if any(r["d"] < 30 for r in t)]
  print(f"\ncones that came within 30 m: {len(close)}, found at least twice: {sum(sum(r['found'] for r in t) > 1 for t in close)}")


if __name__ == "__main__":
  main()
