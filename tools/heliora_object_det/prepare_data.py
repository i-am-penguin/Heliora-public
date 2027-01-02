#!/usr/bin/env python3
"""Download the pictures that evaluate.py measures the road object detector on. Sources and licenses are in README.md.

About 1 GB. Every step skips what is already there.
"""
from __future__ import annotations

import argparse
import collections
import json
import random
import struct
import time
import zipfile
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

from openpilot.selfdrive.controls.lib.heliora_detector.yolox import COCO_ANIMALS

PANDASET = "https://huggingface.co/datasets/georghess/pandaset/resolve/main/pandaset.zip"
COCO = "http://images.cocodataset.org"
OBSTACLES = "https://zenodo.org/api/records/5281633/files/dataset_ObstacleTrack.zip/content"
COCO_LICENCES = {4, 5, 7, 8}  # BY, BY-SA, no known restrictions, US government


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
  """The front camera and the boxes of the drives in val_scenes.txt only, out of a 44 GB archive."""
  from remotezip import RemoteZip
  names = set((Path(__file__).parent / "val_scenes.txt").read_text().split())
  groups = collections.defaultdict(list)
  with RemoteZip(PANDASET) as z:
    for i in z.infolist():
      if not i.is_dir() and names & set(Path(i.filename).parts) and ("/front_camera/" in i.filename or "/annotations/cuboids/" in i.filename):
        groups[str(Path(i.filename).parent)].append(i)

  def get(members: list[zipfile.ZipInfo]) -> None:
    out = [root / "drives" / Path(i.filename).relative_to("pandaset") for i in members]
    if all(p.exists() for p in out):
      return
    first, last = min(i.header_offset for i in members), max(i.header_offset + i.compress_size + 500 for i in members)
    while (r := requests.get(PANDASET, headers={"Range": f"bytes={first}-{last}"}, timeout=300)).status_code == 429:
      time.sleep(float(r.headers.get("retry-after", 60)) + 1)  # too many requests
    r.raise_for_status()
    out[0].parent.mkdir(parents=True, exist_ok=True)
    for i, path in zip(members, out, strict=True):
      at = i.header_offset - first
      name, extra = struct.unpack("<HH", r.content[at + 26:at + 30])
      raw = r.content[at + 30 + name + extra:][:i.compress_size]
      path.write_bytes(zlib.decompress(raw, -15) if i.compress_type == zipfile.ZIP_DEFLATED else raw)
  with ThreadPoolExecutor(2) as pool:
    list(pool.map(get, groups.values()))


def animals(root: Path) -> None:
  """Photos from COCO's validation part, which YOLOX was not trained on."""
  out = root / "animals.json"
  if out.exists():
    return
  with zipfile.ZipFile(fetch(f"{COCO}/annotations/annotations_trainval2017.zip", root / "tables" / "coco.zip")) as z:
    table = json.loads(z.read("annotations/instances_val2017.json"))
  classes = {c: k for k, c in enumerate(sorted(c["id"] for c in table["categories"]))}
  boxes = collections.defaultdict(list)
  for a in table["annotations"]:
    x, y, w, h = a["bbox"]
    if not a["iscrowd"] and classes[a["category_id"]] in COCO_ANIMALS:
      boxes[a["image_id"]].append([x, y, x + w, y + h])
  images = [i for i in table["images"] if boxes[i["id"]] and i["license"] in COCO_LICENCES]
  picked = random.Random(0).sample(images, min(400, len(images)))
  with ThreadPoolExecutor(16) as pool:
    list(pool.map(lambda i: fetch(f"{COCO}/val2017/{i['file_name']}", root / "coco" / i["file_name"]), picked))
  out.write_text(json.dumps([{"file": f"coco/{i['file_name']}", "boxes": boxes[i["id"]]} for i in picked]))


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


def main() -> None:
  p = argparse.ArgumentParser(description=__doc__)
  p.add_argument("--out", type=Path, required=True)
  args = p.parse_args()
  args.out.mkdir(parents=True, exist_ok=True)
  for step in (drives, animals, debris_test):
    print(step.__name__, flush=True)
    step(args.out)


if __name__ == "__main__":
  main()
