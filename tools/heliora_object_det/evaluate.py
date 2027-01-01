#!/usr/bin/env python3
"""How far the detector sees, and how noisy it is, on public recorded drives with measured distances.

Turns the PandaSet pictures into what a comma four would see and runs the car's own code on them: views, model, geometry.
The camera of PandaSet is higher up than the comma, so for distances every box is moved down to where the comma would see it.
"""
from __future__ import annotations

import argparse
import collections
import itertools
import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

from openpilot.common.transformations.camera import DEVICE_CAMERAS
from openpilot.selfdrive.controls.lib.heliora_detector.geometry import OVERHANG_M, RoadCamera
from openpilot.selfdrive.controls.lib.heliora_detector.tracker import ObjectTracker
from openpilot.selfdrive.controls.lib.heliora_detector.views import FAR, NEAR, VIEW_H, VIEW_W, cut_off, cut_view
from openpilot.selfdrive.controls.lib.heliora_detector.yolox import ObjectNet
from tools.heliora_object_det.pandaset import CAMERA_HEIGHT_M, MOUNTING, Scene

COMMA = DEVICE_CAMERAS[("mici", "os04c10")].narrow_road
COMMA_HEIGHT_M = 1.25
RPY = (0.0, -MOUNTING[1], MOUNTING[0])
BANDS = (0, 15, 30, 45, 60, 80, 100)
VIEWS = {"far": FAR, "near": NEAR}
HEIGHTS_PX = (10, 16, 24, 40, 80)
SURE = 0.55  # what the planner acts on


def comma_frame(image: np.ndarray, focal: float, cx: float, cy: float, camera=COMMA) -> np.ndarray:
  """The same picture through the comma's lens. Where it shows more than the original there is grey."""
  k = camera.focal_length / focal
  small = cv2.resize(image, None, fx=k, fy=k, interpolation=cv2.INTER_AREA) if k < 1 else image
  z = 1.0 if k < 1 else k
  m = np.array([[z, 0, camera.width / 2 - cx * k], [0, z, camera.height / 2 - cy * k]])
  return cv2.warpAffine(small, m, (camera.width, camera.height), borderValue=(114, 114, 114))


def warp(image: np.ndarray, scale: float, left: float, top: float, size: tuple[int, int] = (VIEW_W, VIEW_H)) -> np.ndarray:
  """The view whose corner is at (left, top) of the image, with ``scale`` view pixels per image pixel."""
  if scale < 0.75:
    image = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    m = np.array([[1.0, 0.0, -left * scale], [0.0, 1.0, -top * scale]])
  else:
    m = np.array([[scale, 0.0, -left * scale], [0.0, scale, -top * scale]])
  return cv2.warpAffine(image, m, size, borderValue=(114, 114, 114))


def nv12(image: np.ndarray, stride: int = 1408):
  """A camera buffer like camerad's."""
  h, w = image.shape[:2]
  b, g, r = (image[..., i].astype(np.float32) for i in range(3))
  y = 0.299 * r + 0.587 * g + 0.114 * b
  data = np.zeros((h * 3 // 2, stride), np.uint8)
  data[:h, :w] = np.round(y)
  for i, c in enumerate(((b - y) / 1.772, (r - y) / 1.402)):
    data[h:, i:w:2] = np.clip(np.round(cv2.resize(c, (w // 2, h // 2), interpolation=cv2.INTER_AREA) + 128), 0, 255)
  return SimpleNamespace(data=data.tobytes(), width=w, height=h, stride=stride, uv_offset=h * stride)


def overlap(a, b) -> float:
  w, h = min(a[2], b[2]) - max(a[0], b[0]), min(a[3], b[3]) - max(a[1], b[1])
  inter = max(0.0, w) * max(0.0, h)
  return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter)


def drive(job) -> list[dict]:
  """One row per road user and look, found or not, and one per box that is nothing."""
  folder, model, every = job
  cv2.setNumThreads(1)
  net, scene, rows = ObjectNet(model, score_thr=0.1), Scene(folder), []
  camera = RoadCamera(COMMA, RPY, CAMERA_HEIGHT_M)
  lower = RoadCamera(COMMA, RPY, COMMA_HEIGHT_M)
  k = COMMA.focal_length / scene.focal

  def to_comma(b):
    return ((b[0] - scene.cx) * k + COMMA.width / 2, (b[1] - scene.cy) * k + COMMA.height / 2,
            (b[2] - scene.cx) * k + COMMA.width / 2, (b[3] - scene.cy) * k + COMMA.height / 2)

  trackers = {name: ObjectTracker() for name in VIEWS}
  for i in range(every // 2, len(scene), every):
    buf = nv12(comma_frame(scene.image(i), scene.focal, scene.cx, scene.cy))
    objects = [o | {"box": to_comma(o["box"])} for o in scene.objects(i)]
    for name, view in VIEWS.items():
      cut = cut_view(buf, view, camera.horizon, COMMA.focal_length)
      seen = [d for d in net.infer(cut.image) if not cut_off(view, d.box) and not camera.painted(d, cut.to_frame(d.box))]
      # As the planner gets them: with the tracker, which looks at each view every ``every`` frames here
      tracks = trackers[name].update([(d, camera.locate(d, cut.to_frame(d.box))) for d in seen], every * 0.1, 0.0, name)
      found = [replace(d, prob=t.prob, box=cut.to_frame(d.box)) for d in seen for t in tracks if t.misses == 0 and t.box == d.box and t.cls == d.cls]
      side = cut.step * VIEW_W / 2
      for o in objects:
        b, d = o["box"], o["near"] if o["cls"] == "vehicle" else o["ahead"]
        below = cut.to_frame((0, 0, 0, VIEW_H))[3]
        if o["hidden"] > 0.3 or o["cut"] or b[3] > below or b[0] < camera.horizon[0] - side or b[2] > camera.horizon[0] + side:
          continue
        row = {"scene": scene.name, "frame": i, "id": o["id"], "view": name, "cls": o["cls"], "d": d, "y": -o["right"], "prob": 0.0}
        kinds = {"pedestrian", "cyclist"} if o["cls"] in ("pedestrian", "cyclist") else {o["cls"]}
        match = max((f for f in found if f.cls in kinds and overlap(f.box, b) > 0.3), key=lambda f: f.prob, default=None)
        if match is not None:
          box = match.box
          contact = d + (OVERHANG_M if o["cls"] == "vehicle" else 0.0)
          down = COMMA.focal_length * (COMMA_HEIGHT_M - CAMERA_HEIGHT_M) / contact
          seen = replace(match, box=(box[0], box[1] + down, box[2], box[3] + down))
          pos, ground = lower.locate(seen), lower.locate(replace(seen, coco_class=-1))  # with and without what is known about its height
          row |= {"prob": match.prob, "ahead": pos.ahead, "left": pos.left, "ahead_std": pos.ahead_std, "left_std": pos.left_std,
                  "ground": ground.ahead, "tall": (box[3] - box[1]) / COMMA.focal_length,
                  "bottom": (box[3] - camera.horizon[1]) / COMMA.focal_length - CAMERA_HEIGHT_M / contact}
        rows.append(row)
      rows += [{"scene": scene.name, "frame": i, "view": name, "cls": f.cls, "nothing": f.prob, "box": f.box, "in_path": in_path(camera.locate(f))}
               for f in found
               if not any(overlap(f.box, o["box"]) > 0.1 for o in objects)]
      rows.append({"scene": scene.name, "frame": i, "view": name, "looked": True})
  return rows


def in_path(pos) -> bool:
  return abs(pos.left) < 1.6 and pos.ahead < 80


def photos(data: Path, model: Path | None) -> dict[str, list[tuple[float, int]]]:
  """Animals and debris, shown at several sizes. Real pictures, but not from a car's camera."""
  net = ObjectNet(model)
  sets = {"animal": [(r["file"], [b for b in r["boxes"] if b[3] - b[1] > 80]) for r in json.loads((data / "animals.json").read_text())],
          "debris": [(f"debris_test/{r['file']}", r["boxes"]) for r in json.loads((Path(__file__).parent / "debris_test.json").read_text())]}
  out: dict = {}
  for cls, rows in sets.items():
    for height in HEIGHTS_PX:
      hits = []
      for file, boxes in rows:
        image = cv2.imread(str(data / file))
        for b in boxes:
          scale = height / (b[3] - b[1])
          if scale > 1.2:
            continue
          left, top = (b[0] + b[2]) / 2 - VIEW_W / 2 / scale, (b[1] + b[3]) / 2 - VIEW_H / 2 / scale
          truth = [(v - o) * scale for v, o in zip(b, (left, top, left, top), strict=True)]
          hits.append(any(overlap(d.box, truth) > 0.3 for d in net.infer(warp(image, scale, left, top))
                          if d.prob >= SURE and (d.cls == cls or cls == "debris")))
      out[f"photos {cls} {height} px"] = (round(float(np.mean(hits)), 3), len(hits))
  print("\nfound in photos, by height in the view (a box of half a meter at 30 m has 19)")
  for cls in sets:
    print(f"  {cls:<8}" + "  ".join(f"{h} px {100 * out[f'photos {cls} {h} px'][0]:3.0f}% ({out[f'photos {cls} {h} px'][1]})" for h in HEIGHTS_PX))
  return out


def spread(x) -> float:
  """Standard deviation without the outliers."""
  return float(np.diff(np.percentile(x, [15.9, 84.1]))[0] / 2) if len(x) > 4 else float("nan")


def report(rows: list[dict], sure: float = SURE) -> dict:
  out: dict = {}
  users = [r for r in rows if "d" in r]
  for view in VIEWS:
    looks = sum(r["view"] == view and "looked" in r for r in rows)
    wrong = collections.Counter(r["cls"] for r in rows if r["view"] == view and r.get("nothing", 0) >= sure)
    path = collections.Counter(r["cls"] for r in rows if r["view"] == view and r.get("nothing", 0) >= sure and r["in_path"])
    print(f"\n{view} view, {looks} looks. Boxes on nothing, per 1000 looks: "
          + (", ".join(f"{c} {1000 * n / looks:.0f} ({1000 * path[c] / looks:.0f} in our path)" for c, n in sorted(wrong.items())) or "none"))
    out[f"{view} nothing"] = {c: (n / looks, path[c] / looks) for c, n in wrong.items()}
    for cls in ("pedestrian", "cyclist", "vehicle"):
      line = []
      for a, b in itertools.pairwise(BANDS):
        g = [r for r in users if r["view"] == view and r["cls"] == cls and a <= r["d"] < b]
        if len(g) >= 10:
          share = float(np.mean([r["prob"] >= sure for r in g]))
          out[f"{view} {cls} {a}-{b}"] = (round(share, 3), len(g))
          line.append(f"{a}-{b} m {100 * share:3.0f}% ({len(g)})")
      print(f"  found {cls:<10}", "  ".join(line))
  print("\nnoise of the found ones, comma at 1.25 m: distance error in %, middle and spread; expected spread; from the road only; to the side in m")
  for cls in ("pedestrian", "cyclist", "vehicle"):
    for a, b in itertools.pairwise(BANDS):
      g = [r for r in users if r["cls"] == cls and a <= r["d"] < b and r["prob"] >= sure and r["view"] == ("near" if b <= 15 else "far")]
      if len(g) < 25:
        continue
      e = np.array([r["ahead"] / r["d"] - 1 for r in g])
      road = np.array([r["ground"] / r["d"] - 1 for r in g])
      side = np.array([r["left"] - r["y"] for r in g])
      out[f"noise {cls} {a}-{b}"] = {"middle": float(np.median(e)), "spread": spread(e), "side": spread(side)}
      print(f"  {cls:<10} {a:>2}-{b:<3} m {100 * np.median(e):+5.1f} ± {100 * spread(e):4.1f}   {100 * np.mean([r['ahead_std'] / r['d'] for r in g]):4.1f}   "
            f"{100 * np.median(road):+5.1f} ± {100 * spread(road):4.1f}   {np.median(side):+.2f} ± {spread(side):.2f}"
              f" (expected {np.mean([r['left_std'] for r in g]):.2f})"
            f"   direction ± {1000 * spread([r['left'] / r['ahead'] - r['y'] / r['d'] for r in g]):.1f} mrad"
            f"   bottom {1000 * np.median([r['bottom'] for r in g]):+.1f} ± {1000 * spread([r['bottom'] for r in g]):.1f} mrad   n={len(g)}")
  _over_time(users, sure, out)
  return out


def _over_time(users: list[dict], sure: float, out: dict) -> None:
  """Is the noise new in every look, or does it last? The planner takes speeds from how positions change."""
  tracks = collections.defaultdict(dict)
  for r in users:
    if r["view"] == "far":
      tracks[r["scene"], r["id"]][r["frame"]] = r
  print("\nfrom one look to the next, far view, 15 to 60 m")
  for cls in ("pedestrian", "vehicle"):
    for gap in (2, 10):  # 0.2 s and 1 s, needs --every 2 or 1
      along, side, again, missed_again, all_side = [], [], [], [], []
      for t in tracks.values():
        for i, r in t.items():
          q = t.get(i + gap)
          if q is None or r["cls"] != cls or not 15 < r["d"] < 60:
            continue
          (again if r["prob"] >= sure else missed_again).append(q["prob"] >= sure)
          if r["prob"] >= sure and q["prob"] >= sure:
            along.append((q["ahead"] / q["d"] - r["ahead"] / r["d"]) / 2 ** 0.5)
            side.append(((q["left"] - q["y"]) - (r["left"] - r["y"])) / 2 ** 0.5)
            all_side.append(r["left"] - r["y"])
      if len(along) > 20:
        out[f"change {cls} {gap / 10} s"] = {"along": spread(along), "side": spread(side)}
        print(f"  {cls:<10} {gap / 10} s apart: distance {100 * spread(along):.1f}%, side {spread(side):.2f} m (whole error {spread(all_side):.2f}). "
              f"Found again {100 * np.mean(again):.0f}%, found after a miss {100 * np.mean(missed_again):.0f}%  n={len(along)}")


def main() -> None:
  p = argparse.ArgumentParser(description=__doc__)
  p.add_argument("--data", type=Path, required=True, help="folder that prepare_data.py wrote")
  p.add_argument("--model", type=Path, help="default: the one in this repo")
  p.add_argument("--every", type=int, default=2, help="frames of 0.1 s")
  p.add_argument("--workers", type=int, default=4)
  p.add_argument("--json", type=Path)
  args = p.parse_args()
  names = (Path(__file__).parent / "val_scenes.txt").read_text().split()
  folders = [args.data / "drives" / n for n in names]
  with ProcessPoolExecutor(args.workers) as pool:
    rows = [r for part in pool.map(drive, [(f, args.model, args.every) for f in folders]) for r in part]
  out = report(rows) | photos(args.data, args.model)
  if args.json:
    args.json.write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
  main()
