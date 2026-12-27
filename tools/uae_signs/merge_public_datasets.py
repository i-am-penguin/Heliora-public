#!/usr/bin/env python3
"""Map public traffic-sign datasets onto the 32 Heliora UAE classes and merge YOLO splits."""
from __future__ import annotations

import argparse
import csv
import json
import shutil
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image

from openpilot.selfdrive.heliora.uae_signs import SIGN_TO_CLASS_ID, UAESignClass

# GTSRB / GTSDB class id -> UAE class. Unmapped ids become hard negatives (no box).
GTSRB_MAP = {
  1: UAESignClass.SPEED_30,
  2: UAESignClass.SPEED_50,
  3: UAESignClass.SPEED_60,
  4: UAESignClass.SPEED_70,
  5: UAESignClass.SPEED_80,
  7: UAESignClass.SPEED_100,
  8: UAESignClass.SPEED_120,
  9: UAESignClass.NO_OVERTAKING,
  10: UAESignClass.NO_OVERTAKING_TRUCKS,
  13: UAESignClass.GIVE_WAY,
  14: UAESignClass.STOP,
}

TT100K_MAP = {
  "pl30": UAESignClass.SPEED_30,
  "pl40": UAESignClass.SPEED_40,
  "pl50": UAESignClass.SPEED_50,
  "pl60": UAESignClass.SPEED_60,
  "pl70": UAESignClass.SPEED_70,
  "pl80": UAESignClass.SPEED_80,
  "pl90": UAESignClass.SPEED_90,
  "pl100": UAESignClass.SPEED_100,
  "pl110": UAESignClass.SPEED_110,
  "pl120": UAESignClass.SPEED_120,
  "pm55": None,
}

# DFG / Slovenian codes (dataset uses II-1, II-30-40, ...).
DFG_CODE_MAP = {
  "II-1": UAESignClass.GIVE_WAY,
  "II-2": UAESignClass.STOP,
  "II-28": UAESignClass.NO_OVERTAKING,
  "II-29": UAESignClass.NO_OVERTAKING_TRUCKS,
  "II-30-30": UAESignClass.SPEED_30,
  "II-30-40": UAESignClass.SPEED_40,
  "II-30-50": UAESignClass.SPEED_50,
  "II-30-60": UAESignClass.SPEED_60,
  "II-30-70": UAESignClass.SPEED_70,
  "III-29-30": UAESignClass.SPEED_30,
  "III-29-40": UAESignClass.SPEED_40,
  "III-30-30": UAESignClass.SPEED_30,
}

LISA_MAP = {
  "stop": UAESignClass.STOP,
  "yield": UAESignClass.GIVE_WAY,
}

# Augmented LISA YOLO export (Zenodo / Roboflow, CC BY 4.0). US mph speeds are not mapped.
LISA_YOLO_MAP = {
  8: UAESignClass.NO_OVERTAKING,       # doNotPass
  17: UAESignClass.NO_OVERTAKING,      # noPassingZone
  27: UAESignClass.ROUNDABOUT_AHEAD,   # roundabout
  28: UAESignClass.SCHOOL_ZONE,        # school
  43: UAESignClass.STOP,               # stop
  52: UAESignClass.GIVE_WAY,           # yield
}


def yolo_line(cls_id: int, x1: float, y1: float, x2: float, y2: float, w: int, h: int) -> str:
  cx = ((x1 + x2) / 2.0) / w
  cy = ((y1 + y2) / 2.0) / h
  bw = max(0.0, x2 - x1) / w
  bh = max(0.0, y2 - y1) / h
  return f"{cls_id} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}"


def ensure_split_dirs(out: Path, split: str) -> tuple[Path, Path]:
  img = out / "images" / split
  lbl = out / "labels" / split
  img.mkdir(parents=True, exist_ok=True)
  lbl.mkdir(parents=True, exist_ok=True)
  return img, lbl


def copy_existing(src: Path, dst: Path) -> int:
  n = 0
  for split in ("train", "val"):
    simg, slbl = src / "images" / split, src / "labels" / split
    dimg, dlbl = ensure_split_dirs(dst, split)
    if not simg.exists():
      continue
    for p in simg.glob("*.jpg"):
      shutil.copy2(p, dimg / p.name)
      lp = slbl / (p.stem + ".txt")
      if lp.exists():
        shutil.copy2(lp, dlbl / lp.name)
      else:
        (dlbl / (p.stem + ".txt")).write_text("", encoding="utf-8")
      n += 1
  return n


def add_image(dst: Path, split: str, name: str, image: Image.Image, lines: list[str]) -> None:
  dimg, dlbl = ensure_split_dirs(dst, split)
  image.convert("RGB").save(dimg / f"{name}.jpg", quality=88)
  (dlbl / f"{name}.txt").write_text(("\n".join(lines) + ("\n" if lines else "")), encoding="utf-8")


def ingest_gtsdb(zip_path: Path, extract_dir: Path, dst: Path, stats: dict) -> None:
  if not zip_path.exists():
    stats["gtsdb"] = {"images_used": 0, "status": "missing"}
    return
  extract_dir.mkdir(parents=True, exist_ok=True)
  if not any(extract_dir.rglob("gt.txt")):
    with zipfile.ZipFile(zip_path) as z:
      z.extractall(extract_dir)
  gt = next(extract_dir.rglob("gt.txt"))
  root = gt.parent
  used = mapped = 0
  rows = list(csv.reader(gt.open(), delimiter=";"))
  by_img: dict[str, list] = {}
  for row in rows:
    if len(row) < 6:
      continue
    by_img.setdefault(row[0], []).append(row)
  for i, (fname, anns) in enumerate(sorted(by_img.items())):
    ppm = root / fname
    if not ppm.exists():
      continue
    im = Image.open(ppm).convert("RGB")
    w, h = im.size
    lines = []
    for row in anns:
      cid = int(float(row[5]))
      sign = GTSRB_MAP.get(cid)
      if sign is None:
        continue
      x1, y1, x2, y2 = map(float, row[1:5])
      lines.append(yolo_line(SIGN_TO_CLASS_ID[sign], x1, y1, x2, y2, w, h))
      mapped += 1
    split = "val" if i % 5 == 0 else "train"
    add_image(dst, split, f"gtsdb_{i:04d}", im, lines)
    used += 1
  stats["gtsdb"] = {"images_used": used, "mapped_boxes": mapped, "status": "ok"}


def ingest_gtsrb_crops(train_zip: Path, extract_dir: Path, dst: Path, stats: dict, max_per_class: int = 220) -> None:
  """Composite a subset of mapped GTSRB crops onto blank canvases as detection samples."""
  if not train_zip.exists():
    stats["gtsrb"] = {"images_used": 0, "status": "missing"}
    return
  extract_dir.mkdir(parents=True, exist_ok=True)
  marker = extract_dir / "GTSRB"
  if not marker.exists():
    with zipfile.ZipFile(train_zip) as z:
      z.extractall(extract_dir)
  images_root = next(extract_dir.rglob("Final_Training/Images"), None)
  if images_root is None:
    stats["gtsrb"] = {"images_used": 0, "status": "extract_failed"}
    return
  used = 0
  rng = np.random.default_rng(0)
  for cid, sign in GTSRB_MAP.items():
    folder = images_root / f"{cid:05d}"
    if not folder.exists():
      continue
    crops = sorted(folder.glob("*.ppm"))
    rng.shuffle(crops)
    for j, crop_path in enumerate(crops[:max_per_class]):
      crop = Image.open(crop_path).convert("RGB")
      side = int(rng.integers(48, 140))
      crop = crop.resize((side, side), Image.Resampling.BILINEAR)
      canvas = Image.new("RGB", (640, 360), (int(rng.integers(70, 160)), int(rng.integers(70, 150)), int(rng.integers(60, 130))))
      x = int(rng.integers(8, 640 - side - 8))
      y = int(rng.integers(8, 220))
      canvas.paste(crop, (x, y))
      line = yolo_line(SIGN_TO_CLASS_ID[sign], x, y, x + side, y + side, 640, 360)
      split = "val" if j % 6 == 0 else "train"
      add_image(dst, split, f"gtsrb_{cid:02d}_{j:03d}", canvas, [line])
      used += 1
  stats["gtsrb"] = {"images_used": used, "status": "ok", "note": "mapped crops composited; official licence unstated"}


def ingest_dfg(img_tar: Path, annot_zip: Path, extract_dir: Path, dst: Path, stats: dict, max_images: int = 2200) -> None:
  if not annot_zip.exists():
    stats["dfg"] = {"images_used": 0, "status": "annotations_missing"}
    return
  extract_dir.mkdir(parents=True, exist_ok=True)
  annot_dir = extract_dir / "annot"
  if not annot_dir.exists():
    annot_dir.mkdir()
    with zipfile.ZipFile(annot_zip) as z:
      z.extractall(annot_dir)
  jsons = sorted(annot_dir.rglob("*.json"))
  if not jsons:
    stats["dfg"] = {"images_used": 0, "status": "no_json"}
    return
  cats: dict[int, str] = {}
  images: dict[tuple[str, int], dict] = {}
  anns_by_img: dict[tuple[str, int], list] = {}
  for jp in jsons:
    coco = json.loads(jp.read_text())
    for c in coco.get("categories", []):
      cats[c["id"]] = c.get("name", "")
    for im in coco.get("images", []):
      images[(jp.stem, im["id"])] = im
    for ann in coco.get("annotations", []):
      if ann.get("ignore"):
        continue
      anns_by_img.setdefault((jp.stem, ann["image_id"]), []).append(ann)

  img_root = extract_dir / "JPEGImages"
  if img_tar.exists() and (not img_root.exists() or len(list(img_root.glob("*.jpg"))) < 100):
    import tarfile
    img_root.mkdir(parents=True, exist_ok=True)
    with tarfile.open(img_tar, "r:bz2") as tar:
      tar.extractall(extract_dir)

  used = mapped = 0
  for i, (img_key, meta) in enumerate(sorted(images.items(), key=lambda kv: kv[0][1])):
    if used >= max_images:
      break
    fname = Path(meta["file_name"]).name
    path = img_root / fname
    if not path.exists():
      hits = list(extract_dir.rglob(fname))
      if not hits:
        continue
      path = hits[0]
    im = Image.open(path).convert("RGB")
    w, h = im.size
    lines = []
    for ann in anns_by_img.get(img_key, []):
      name = cats.get(ann["category_id"], "")
      sign = DFG_CODE_MAP.get(name)
      if sign is None:
        continue
      x, y, bw, bh = ann["bbox"]
      lines.append(yolo_line(SIGN_TO_CLASS_ID[sign], x, y, x + bw, y + bh, w, h))
      mapped += 1
    if not lines:
      continue
    split = "val" if used % 6 == 0 else "train"
    add_image(dst, split, f"dfg_{used:05d}", im, lines)
    used += 1
  stats["dfg"] = {"images_used": used, "mapped_boxes": mapped, "status": "ok"}


def ingest_tt100k(zip_path: Path, extract_dir: Path, dst: Path, stats: dict, max_images: int = 2200) -> None:
  if not zip_path.exists():
    stats["tt100k"] = {"images_used": 0, "status": "missing"}
    return
  extract_dir.mkdir(parents=True, exist_ok=True)
  if not (extract_dir / "annotations_all.json").exists() and not list(extract_dir.rglob("annotations_all.json")):
    try:
      with zipfile.ZipFile(zip_path) as z:
        z.extractall(extract_dir)
    except zipfile.BadZipFile:
      stats["tt100k"] = {"images_used": 0, "status": "incomplete_zip"}
      return
  ann_path = next(extract_dir.rglob("annotations_all.json"), None) or next(extract_dir.rglob("annotations.json"), None)
  if ann_path is None:
    stats["tt100k"] = {"images_used": 0, "status": "no_annotations"}
    return
  data = json.loads(ann_path.read_text())
  imgs = data.get("imgs", data)
  used = mapped = 0
  root = ann_path.parent
  for img_id, meta in imgs.items():
    if used >= max_images:
      break
    if not isinstance(meta, dict) or "objects" not in meta:
      continue
    rel = meta.get("path") or f"train/{img_id}.jpg"
    path = root / rel
    if not path.exists():
      hits = list(root.rglob(f"{img_id}.jpg"))
      if not hits:
        continue
      path = hits[0]
    lines = []
    im = Image.open(path).convert("RGB")
    w, h = im.size
    for obj in meta["objects"]:
      cat = str(obj.get("category", ""))
      sign = TT100K_MAP.get(cat)
      if sign is None:
        # also accept names like pl80_xxx
        for key, mapped_sign in TT100K_MAP.items():
          if mapped_sign and cat.startswith(key):
            sign = mapped_sign
            break
      if sign is None:
        continue
      bb = obj.get("bbox", {})
      x1, y1 = float(bb.get("xmin", 0)), float(bb.get("ymin", 0))
      x2, y2 = float(bb.get("xmax", 0)), float(bb.get("ymax", 0))
      lines.append(yolo_line(SIGN_TO_CLASS_ID[sign], x1, y1, x2, y2, w, h))
      mapped += 1
    if not lines:
      continue
    split = "val" if used % 6 == 0 else "train"
    add_image(dst, split, f"tt100k_{used:05d}", im, lines)
    used += 1
  stats["tt100k"] = {"images_used": used, "mapped_boxes": mapped, "status": "ok"}


def ingest_lisa(zip_path: Path, extract_dir: Path, dst: Path, stats: dict, max_images: int = 1200) -> None:
  if not zip_path.exists():
    stats["lisa"] = {"images_used": 0, "status": "missing"}
    return
  extract_dir.mkdir(parents=True, exist_ok=True)
  if not any(extract_dir.rglob("*.csv")):
    try:
      with zipfile.ZipFile(zip_path) as z:
        z.extractall(extract_dir)
    except zipfile.BadZipFile:
      stats["lisa"] = {"images_used": 0, "status": "bad_zip"}
      return
  csvs = list(extract_dir.rglob("*.csv"))
  used = mapped = 0
  # LISA CSVs typically: Filename;Annotation tag;Upper left;Lower right;...
  frames: dict[str, list] = {}
  for csv_path in csvs:
    try:
      text = csv_path.read_text(errors="replace")
    except Exception:
      continue
    dialect_delim = ";" if text.count(";") > text.count(",") else ","
    reader = csv.reader(text.splitlines(), delimiter=dialect_delim)
    header = next(reader, None)
    if not header:
      continue
    for row in reader:
      if len(row) < 5:
        continue
      frames.setdefault(row[0], []).append(row)
  for i, (fname, rows) in enumerate(frames.items()):
    if used >= max_images:
      break
    hits = list(extract_dir.rglob(Path(fname).name))
    if not hits:
      continue
    im = Image.open(hits[0]).convert("RGB")
    w, h = im.size
    lines = []
    for row in rows:
      tag = row[1].strip().lower()
      sign = LISA_MAP.get(tag)
      if sign is None:
        continue
      # coordinates may be "x, y" pairs in columns 2 and 3
      try:
        if "," in row[2]:
          x1, y1 = [float(v) for v in row[2].split(",")]
          x2, y2 = [float(v) for v in row[3].split(",")]
        else:
          x1, y1, x2, y2 = map(float, row[2:6])
      except Exception:
        continue
      lines.append(yolo_line(SIGN_TO_CLASS_ID[sign], x1, y1, x2, y2, w, h))
      mapped += 1
    split = "val" if used % 6 == 0 else "train"
    add_image(dst, split, f"lisa_{used:04d}", im, lines)
    used += 1
  stats["lisa"] = {"images_used": used, "mapped_boxes": mapped, "status": "ok" if used else "parsed_zero"}


def ingest_lisa_yolo(zip_path: Path, extract_dir: Path, dst: Path, stats: dict, max_images: int = 1200) -> None:
  """Ingest the CC BY 4.0 augmented LISA YOLO export. Unmapped US signs become background."""
  if not zip_path.exists() or zip_path.stat().st_size < 1000:
    stats["lisa"] = {"images_used": 0, "status": "missing"}
    return
  extract_dir.mkdir(parents=True, exist_ok=True)
  if not any(extract_dir.rglob("data.yaml")):
    try:
      with zipfile.ZipFile(zip_path) as z:
        z.extractall(extract_dir)
    except zipfile.BadZipFile:
      stats["lisa"] = {"images_used": 0, "status": "bad_zip"}
      return
  label_paths = sorted(p for p in extract_dir.rglob("*.txt") if p.parent.name == "labels")
  used = mapped = negatives = 0
  for lbl in label_paths:
    if used >= max_images:
      break
    img = None
    for ext in (".jpg", ".jpeg", ".png"):
      cand = lbl.parent.parent / "images" / (lbl.stem + ext)
      if cand.exists():
        img = cand
        break
    if img is None:
      continue
    lines = []
    for raw in lbl.read_text(encoding="utf-8", errors="replace").splitlines():
      parts = raw.split()
      if len(parts) != 5:
        continue
      sign = LISA_YOLO_MAP.get(int(float(parts[0])))
      if sign is None:
        continue
      cls, cx, cy, bw, bh = parts
      lines.append(f"{SIGN_TO_CLASS_ID[sign]} {float(cx):.6f} {float(cy):.6f} {float(bw):.6f} {float(bh):.6f}")
      mapped += 1
    # Keep a bounded set of unmapped US frames as distractor negatives.
    if not lines:
      if negatives >= max_images // 4:
        continue
      negatives += 1
    im = Image.open(img).convert("RGB")
    split = "val" if used % 6 == 0 else "train"
    add_image(dst, split, f"lisa_{used:05d}", im, lines)
    used += 1
  stats["lisa"] = {
    "images_used": used,
    "mapped_boxes": mapped,
    "distractor_negatives": negatives,
    "status": "ok" if used else "parsed_zero",
    "licence": "CC BY 4.0",
  }


def merge(args) -> dict:
  dst = args.out_dir
  if dst.exists():
    shutil.rmtree(dst)
  dst.mkdir(parents=True)
  stats: dict = {}
  stats["synthetic_plus_arts"] = {"images_used": copy_existing(args.base_dir, dst), "status": "ok"}
  ingest_gtsdb(args.gtsdb_zip, args.work_dir / "gtsdb", dst, stats)
  ingest_gtsrb_crops(args.gtsrb_zip, args.work_dir / "gtsrb", dst, stats)
  ingest_dfg(args.dfg_images, args.dfg_annot, args.work_dir / "dfg", dst, stats)
  ingest_tt100k(args.tt100k_zip, args.work_dir / "tt100k", dst, stats)
  lisa_zip = args.lisa_zip if args.lisa_zip.exists() and args.lisa_zip.stat().st_size > 1000 else args.lisa_frames_zip
  if lisa_zip.exists() and zipfile.is_zipfile(lisa_zip):
    with zipfile.ZipFile(lisa_zip) as z:
      yolo = any(name.endswith("data.yaml") for name in z.namelist())
    if yolo:
      ingest_lisa_yolo(lisa_zip, args.work_dir / "lisa", dst, stats)
    else:
      ingest_lisa(lisa_zip, args.work_dir / "lisa", dst, stats)
  else:
    stats["lisa"] = {"images_used": 0, "status": "missing"}
  n_train = len(list((dst / "images" / "train").glob("*.jpg")))
  n_val = len(list((dst / "images" / "val").glob("*.jpg")))
  stats["merged_train"] = n_train
  stats["merged_val"] = n_val
  (dst / "merge_stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
  return stats


def main() -> None:
  ap = argparse.ArgumentParser()
  ap.add_argument("--base-dir", type=Path, default=Path("/tmp/uae_signs_data/detect"))
  ap.add_argument("--out-dir", type=Path, default=Path("/tmp/uae_signs_data/merged"))
  ap.add_argument("--work-dir", type=Path, default=Path("/tmp/uae_signs_data/extracted"))
  ap.add_argument("--gtsdb-zip", type=Path, default=Path("/tmp/uae_signs_data/downloads/FullIJCNN2013.zip"))
  ap.add_argument("--gtsrb-zip", type=Path, default=Path("/tmp/uae_signs_data/downloads/GTSRB_Final_Training_Images.zip"))
  ap.add_argument("--dfg-images", type=Path, default=Path("/tmp/uae_signs_data/downloads/DFG_JPEGImages.tar.bz2"))
  ap.add_argument("--dfg-annot", type=Path, default=Path("/tmp/uae_signs_data/downloads/DFG-tsd-annot-json.zip"))
  ap.add_argument("--tt100k-zip", type=Path, default=Path("/tmp/uae_signs_data/downloads/tt100k_2021.zip"))
  ap.add_argument("--lisa-zip", type=Path, default=Path("/tmp/uae_signs_data/downloads/LISA_TS.zip"))
  ap.add_argument("--lisa-frames-zip", type=Path, default=Path("/tmp/uae_signs_data/downloads/signDatabasePublicFramesOnly.zip"))
  args = ap.parse_args()
  print(json.dumps(merge(args), indent=2))


if __name__ == "__main__":
  main()
