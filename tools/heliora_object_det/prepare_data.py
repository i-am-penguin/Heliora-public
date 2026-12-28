#!/usr/bin/env python3
"""Download and label the training data of the road object detector. Sources and licenses are in README.md.

Needs about 12 GB and an hour on a PC, most of it for labeling the drives with D-FINE. Every step skips what is already there.
"""
from __future__ import annotations

import argparse
import collections
import csv
import json
import random
import struct
import zipfile
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import requests

from tools.heliora_object_det.pandaset import Scene, scenes
from tools.heliora_object_det.train_objects import CAMEL

PANDASET = "https://huggingface.co/datasets/georghess/pandaset/resolve/main/pandaset.zip"
OPEN_IMAGES = "https://storage.googleapis.com/openimages"
OPEN_IMAGES_PICTURES = "https://open-images-dataset.s3.amazonaws.com"
COCO = "http://images.cocodataset.org"
OBSTACLES = "https://zenodo.org/api/records/5281633/files/dataset_ObstacleTrack.zip/content"
TEACHER = "ustc-community/dfine-large-obj2coco-e25"  # Apache-2.0
CAMEL_ID = "/m/01x_v"
COCO_LICENCES = {4, 5, 7, 8}  # BY, BY-SA, no known restrictions, US government
CUTOUTS = {"Camel": 2000, "Box": 450, "Wheel": 350, "Plastic bag": 450, "Barrel": 350, "Suitcase": 300, "Waste container": 300, "Backpack": 250}
CUTOUTS |= dict.fromkeys(("Luggage and bags", "Toy", "Football", "Boot", "Pillow", "Couch", "Chest of drawers", "Flowerpot", "Toilet", "Surfboard",
                          "Skateboard", "Teddy bear", "Bottle", "Bowl", "Jug", "Canoe", "Towel", "Studio couch", "Washing machine", "Filing cabinet",
                          "Handbag", "Ball (Object)", "Punching bag", "Hat", "Kettle", "Briefcase", "Glove", "Pumpkin", "Trousers"), 110)


def fetch(url: str, path: Path) -> Path:
  if not path.exists():
    path.parent.mkdir(parents=True, exist_ok=True)
    with requests.get(url, stream=True, timeout=60) as r:
      r.raise_for_status()
      with path.with_suffix(".part").open("wb") as f:
        for chunk in r.iter_content(1 << 20):
          f.write(chunk)
    path.with_suffix(".part").rename(path)
  return path


def drives(root: Path) -> None:
  """The front camera and the boxes only: 2 GB out of a 44 GB archive."""
  from remotezip import RemoteZip
  groups = collections.defaultdict(list)
  with RemoteZip(PANDASET) as z:
    for i in z.infolist():
      if not i.is_dir() and ("/front_camera/" in i.filename or "/annotations/cuboids/" in i.filename):
        groups[str(Path(i.filename).parent)].append(i)

  def get(members: list[zipfile.ZipInfo]) -> None:
    out = [root / "drives" / Path(i.filename).relative_to("pandaset") for i in members]
    if all(p.exists() for p in out):
      return
    first, last = min(i.header_offset for i in members), max(i.header_offset + i.compress_size + 500 for i in members)
    r = requests.get(PANDASET, headers={"Range": f"bytes={first}-{last}"}, timeout=300)
    r.raise_for_status()
    out[0].parent.mkdir(parents=True, exist_ok=True)
    for i, path in zip(members, out, strict=True):
      at = i.header_offset - first
      name, extra = struct.unpack("<HH", r.content[at + 26:at + 30])
      raw = r.content[at + 30 + name + extra:][:i.compress_size]
      path.write_bytes(zlib.decompress(raw, -15) if i.compress_type == zipfile.ZIP_DEFLATED else raw)
  with ThreadPoolExecutor(8) as pool:
    list(pool.map(get, groups.values()))


def camels(root: Path) -> None:
  for split, table in (("train", "v6/oidv6-train-annotations-bbox.csv"), ("validation", "v5/validation-annotations-bbox.csv"),
                       ("test", "v5/test-annotations-bbox.csv")):
    out = root / f"camels_{split}.json"
    if out.exists():
      continue
    boxes = collections.defaultdict(list)
    with fetch(f"{OPEN_IMAGES}/{table}", root / "tables" / f"{split}.csv").open() as f:
      for r in csv.DictReader(f):
        if r["LabelName"] == CAMEL_ID:
          boxes[r["ImageID"]].append([float(r[k]) for k in ("XMin", "YMin", "XMax", "YMax")] + [r["IsGroupOf"] == "1"])
    with ThreadPoolExecutor(24) as pool:
      list(pool.map(lambda i, s=split: fetch(f"{OPEN_IMAGES_PICTURES}/{s}/{i}.jpg", root / "camels" / s / f"{i}.jpg"), boxes))
    out.write_text(json.dumps(boxes))


def cutouts(root: Path) -> None:
  """Objects cut out along their outline, to be put on roads."""
  from remotezip import RemoteZip
  names = dict(csv.reader(fetch(f"{OPEN_IMAGES}/v7/oidv7-class-descriptions-boxable.csv", root / "tables" / "names.csv").open()))
  table = fetch(f"{OPEN_IMAGES}/v5/train-annotations-object-segmentation.csv", root / "tables" / "masks.csv")
  rows = collections.defaultdict(list)
  for r in csv.DictReader(table.open()):
    x1, x2, y1, y2 = (float(r[k]) for k in ("BoxXMin", "BoxXMax", "BoxYMin", "BoxYMax"))
    name = names.get(r["LabelName"], "")
    whole = float(r["PredictedIoU"]) > 0.85 and (x2 - x1) * (y2 - y1) > 0.03 and min(x1, y1) > 0.01 and max(x2, y2) < 0.99
    if name in CUTOUTS and (whole or name == "Camel"):
      rows[name].append((r["MaskPath"], r["ImageID"]))
  archives = collections.defaultdict(list)
  for name, members in rows.items():
    for mask, picture in random.Random(0).sample(sorted(members), min(CUTOUTS[name], len(members))):
      archives[mask[0]].append((name, mask, picture))
  (root / "cutouts").mkdir(exist_ok=True)

  def get(key: str) -> None:
    with RemoteZip(f"{OPEN_IMAGES}/v5/train-masks/train-masks-{key}.zip") as z:
      for name, mask_path, picture in archives[key]:
        out = root / "cutouts" / f"{name.split()[0]}_{mask_path}"
        if out.exists():
          continue
        jpg = requests.get(f"{OPEN_IMAGES_PICTURES}/train/{picture}.jpg", timeout=60).content
        image = cv2.imdecode(np.frombuffer(jpg, np.uint8), cv2.IMREAD_COLOR)
        mask = cv2.imdecode(np.frombuffer(z.read(mask_path), np.uint8), cv2.IMREAD_GRAYSCALE)
        if image is None or mask is None:
          continue
        mask = cv2.resize(mask, image.shape[1::-1])
        ys, xs = np.nonzero(mask > 127)
        if len(ys) < 400:
          continue
        part = np.s_[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
        cut = np.dstack([image[part], mask[part]])
        if (k := 400 / max(cut.shape[:2])) < 1:
          cut = cv2.resize(cut, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
        cv2.imwrite(str(out), cut)
  with ThreadPoolExecutor(16) as pool:
    list(pool.map(get, archives))


def coco(root: Path) -> None:
  """Ordinary photos, so that the model does not forget what it knew."""
  archive = fetch(f"{COCO}/annotations/annotations_trainval2017.zip", root / "tables" / "coco.zip")
  for split, count in (("train2017", (2600, 1400, 1000)), ("val2017", (800, 400, 0))):
    out = root / f"coco_{split}.json"
    if out.exists():
      continue
    with zipfile.ZipFile(archive) as z:
      table = json.loads(z.read(f"annotations/instances_{split}.json"))
    classes = {c: k for k, c in enumerate(sorted(c["id"] for c in table["categories"]))}
    boxes = collections.defaultdict(list)
    for a in table["annotations"]:
      x, y, w, h = a["bbox"]
      boxes[a["image_id"]].append([-1 if a["iscrowd"] else classes[a["category_id"]], x, y, x + w, y + h])
    groups: tuple[list, list, list] = ([], [], [])
    for i in table["images"]:
      seen = {b[0] for b in boxes[i["id"]]}
      if seen and i["license"] in COCO_LICENCES:
        groups[0 if seen & {1, 2, 3, 5, 7} else 1 if seen & set(range(16, 24)) else 2].append(i)
    rng = random.Random(0)
    picked = [i for g, n in zip(groups, count, strict=True) for i in rng.sample(g, min(n, len(g)))]
    with ThreadPoolExecutor(16) as pool:
      list(pool.map(lambda i, s=split: fetch(f"{COCO}/{s}/{i['file_name']}", root / "coco" / i["file_name"]), picked))
    out.write_text(json.dumps([{"file": f"coco/{i['file_name']}", "boxes": boxes[i["id"]]} for i in picked]))


class Teacher:
  """D-FINE-L: far better than YOLOX-Nano, far too slow for the car."""

  def __init__(self) -> None:
    import torch
    from transformers import DFineForObjectDetection
    self.torch, self.device = torch, "cuda" if torch.cuda.is_available() else "cpu"
    self.model = DFineForObjectDetection.from_pretrained(TEACHER).eval().to(self.device)

  def __call__(self, image: np.ndarray) -> np.ndarray:
    """Rows of class, score, box."""
    h, w = (32 * round(n / 32) for n in image.shape[:2])
    x = self.torch.from_numpy(cv2.resize(image, (w, h))[:, :, ::-1].copy()).permute(2, 0, 1)[None].float().to(self.device) / 255
    with self.torch.no_grad():
      out = self.model(pixel_values=x)
    score, cls = out.logits[0].sigmoid().max(-1)
    c = out.pred_boxes[0].cpu().numpy() * np.tile([image.shape[1], image.shape[0]], 2)
    rows = np.column_stack([cls.cpu().numpy(), score.cpu().numpy(), c[:, :2] - c[:, 2:] / 2, c[:, :2] + c[:, 2:] / 2])
    return rows[rows[:, 1] > 0.2]


def debris_test(root: Path) -> None:
  """Real things on real roads, never trained on. debris_test.json has the boxes."""
  from remotezip import RemoteZip
  wanted = {r["file"] for r in json.loads((Path(__file__).parent / "debris_test.json").read_text())}
  folder = root / "debris_test"
  folder.mkdir(exist_ok=True)
  if all((folder / name).exists() for name in wanted):
    return
  with RemoteZip(OBSTACLES) as z:
    for i in z.infolist():
      if (name := Path(i.filename).name) in wanted:
        (folder / name).write_bytes(z.read(i))


def overlap(a: np.ndarray, b: np.ndarray) -> np.ndarray:
  """IoU of one box with many."""
  if not len(b):
    return np.zeros(0)
  w = np.minimum(a[2], b[:, 2]) - np.maximum(a[0], b[:, 0])
  h = np.minimum(a[3], b[:, 3]) - np.maximum(a[1], b[:, 1])
  inter = np.maximum(0, w) * np.maximum(0, h)
  return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1]) - inter)


def without_doubles(found: np.ndarray) -> np.ndarray:
  """D-FINE reports one van as a car and as a truck. Keep the surer one."""
  road = np.isin(found[:, 0], (2, 5, 7))
  keep: list[int] = []
  for i in np.argsort(-found[:, 1]):
    same = [k for k in keep if (road[i] and road[k]) or found[i, 0] == found[k, 0]]
    if not np.any(overlap(found[i, 2:], found[same, 2:]) > 0.7):
      keep.append(int(i))
  return found[keep]


def drive_boxes(scene: Scene, i: int, found: np.ndarray, sure: float = 0.4) -> list[list[float]]:
  """The teacher's boxes, plus the measured road users that it overlooked."""
  keep = found[found[:, 1] > sure]
  out = [[float(r[0]), *map(float, r[2:])] for r in keep]
  for o in scene.objects(i):
    b = np.array(o["box"])
    if o["hidden"] > 0.3 or o["ahead"] > 90 or o["cls"] == "animal" or np.any(overlap(b, found[:, 2:]) > 0.25):
      continue
    if o["cls"] == "cyclist" or b[3] - b[1] < 16:  # with or without its rider, or too small to be sure that it can be seen
      out.append([-1.0, *map(float, b)])
    elif o["cls"] == "pedestrian":
      middle, half = (b[0] + b[2]) / 2, 0.35 * (b[2] - b[0])
      out.append([0.0, float(middle - half), float(b[1]), float(middle + half), float(b[3])])
    else:
      out.append([2.0, *map(float, b)])
  return out


def label(root: Path, frames: int, use_teacher: bool) -> None:
  """Write data.json, which is all that train_objects.py reads."""
  held_out = set((Path(__file__).parent / "val_scenes.txt").read_text().split())
  cache = root / "teacher"
  cache.mkdir(exist_ok=True)
  teacher: Teacher | None = None

  def found_in(name: str, path: Path, rows: slice | None = None) -> np.ndarray | None:
    nonlocal teacher
    saved = cache / f"{name}.npy"
    if not saved.exists():
      if not use_teacher:
        return None
      teacher = teacher or Teacher()
      image = cv2.imread(str(path))[rows or slice(None)]
      found = teacher(image)
      found[:, [3, 5]] += rows.start if rows else 0
      np.save(saved, found)
    return without_doubles(np.load(saved))

  data = []
  for scene in scenes(root / "drives"):
    if scene.name in held_out:
      continue
    for i in range(5, len(scene), max(1, len(scene) // frames)):
      path = scene.image_path(i)
      if (found := found_in(f"{scene.name}_{i:02d}", path, slice(183, 951))) is not None:
        data.append({"kind": "drive", "split": "train", "file": str(path.relative_to(root)), "focal": scene.focal, "horizon": scene.horizon,
                     "height": 2.18, "boxes": drive_boxes(scene, i, found)})
  for split in ("train", "validation", "test"):
    for name, camel_boxes in json.loads((root / f"camels_{split}.json").read_text()).items():
      path = root / "camels" / split / f"{name}.jpg"
      h, w = cv2.imread(str(path)).shape[:2]
      boxes = [[-1 if group else CAMEL, x1 * w, y1 * h, x2 * w, y2 * h] for x1, y1, x2, y2, group in camel_boxes]
      if split == "train":
        # Only the camels have boxes. The teacher adds the rest, and its other animals are camels again.
        if (found := found_in(f"camel_{name}", path)) is None:
          continue
        boxes += [[float(r[0]), *map(float, r[2:])] for r in found if r[1] > 0.4 and not 14 <= r[0] < 24]
      data.append({"kind": "camel", "split": "train" if split == "train" else "val", "file": str(path.relative_to(root)), "boxes": boxes})
  for split in ("train", "val"):
    data += [{"kind": "coco", "split": split, **row} for row in json.loads((root / f"coco_{split}2017.json").read_text())]
  (root / "data.json").write_text(json.dumps(data))
  print(collections.Counter((r["kind"], r["split"]) for r in data))


def main() -> None:
  p = argparse.ArgumentParser(description=__doc__)
  p.add_argument("--out", type=Path, required=True)
  p.add_argument("--frames", type=int, default=40, help="pictures of each drive. The model in this repo had 8")
  p.add_argument("--no-teacher", action="store_true", help="only use the pictures that the teacher has labeled already")
  args = p.parse_args()
  args.out.mkdir(parents=True, exist_ok=True)
  for step in (drives, camels, cutouts, coco, debris_test, label):
    print(step.__name__, flush=True)
    step(args.out, args.frames, not args.no_teacher) if step is label else step(args.out)


if __name__ == "__main__":
  main()
