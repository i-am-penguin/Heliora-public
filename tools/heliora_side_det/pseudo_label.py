#!/usr/bin/env python3
"""
Pseudo-label the owner's TeslaCam USB footage and optionally fine-tune YOLOX-Nano.

Expected layout (Tesla USB):
  TeslaCam/SavedClips|SentryClips|RecentClips/<timestamp>/<timestamp>-<camera>.mp4

Cameras: front, left_repeater, right_repeater, left_pillar, right_pillar, back

The owner owns this footage, so the resulting fine-tune is deployable.
Public eval clips must not be passed to this trainer.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys

from tools.heliora_side_det.teacher import CLS_TO_COCO, Owlv2Teacher

CLIP_DIRS = ("SavedClips", "SentryClips", "RecentClips")
CAMERAS = ("front", "left_repeater", "right_repeater", "left_pillar", "right_pillar", "back")
NAME_RE = re.compile(
  r"^(?P<ts>.+)-(?P<cam>front|left_repeater|right_repeater|left_pillar|right_pillar|back)\.mp4$",
  re.IGNORECASE,
)


def discover_teslacam(root: str) -> list[dict]:
  found = []
  roots = [root]
  tesla = os.path.join(root, "TeslaCam")
  if os.path.isdir(tesla):
    roots.append(tesla)
  for base in roots:
    for clip_kind in CLIP_DIRS:
      kind_dir = os.path.join(base, clip_kind)
      if not os.path.isdir(kind_dir):
        continue
      for ts in sorted(os.listdir(kind_dir)):
        ts_dir = os.path.join(kind_dir, ts)
        if not os.path.isdir(ts_dir):
          continue
        for name in sorted(os.listdir(ts_dir)):
          m = NAME_RE.match(name)
          if not m:
            continue
          found.append({
            "path": os.path.join(ts_dir, name),
            "kind": clip_kind,
            "timestamp": ts,
            "camera": m.group("cam").lower(),
          })
  return found


def extract_clip_frames(video_path: str, out_dir: str, stride: int, max_frames: int) -> list[str]:
  import cv2
  os.makedirs(out_dir, exist_ok=True)
  cap = cv2.VideoCapture(video_path)
  saved = []
  idx = 0
  stem = os.path.splitext(os.path.basename(video_path))[0]
  while True:
    ok, frame = cap.read()
    if not ok:
      break
    if idx % max(1, stride) == 0:
      fn = f"{stem}_{idx:05d}.jpg"
      cv2.imwrite(os.path.join(out_dir, fn), frame)
      saved.append(fn)
      if len(saved) >= max_frames:
        break
    idx += 1
  cap.release()
  return saved


def build_dataset(clips: list[dict], out_dir: str, teacher: Owlv2Teacher, stride: int, max_frames: int) -> dict:
  import cv2
  img_dir = os.path.join(out_dir, "images")
  os.makedirs(img_dir, exist_ok=True)
  images, annotations = [], []
  img_id = ann_id = 1
  for clip in clips:
    frames = extract_clip_frames(clip["path"], img_dir, stride, max_frames)
    for fname in frames:
      bgr = cv2.imread(os.path.join(img_dir, fname))
      if bgr is None:
        continue
      h, w = bgr.shape[:2]
      images.append({
        "id": img_id, "file_name": fname, "width": w, "height": h,
        "camera": clip["camera"], "timestamp": clip["timestamp"], "kind": clip["kind"],
        "source": "owner_teslacam",
      })
      rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
      for box in teacher.detect(rgb):
        annotations.append({
          "id": ann_id, "image_id": img_id, "category_id": CLS_TO_COCO[box.cls_name],
          "bbox": [box.x1, box.y1, box.x2 - box.x1, box.y2 - box.y1],
          "area": (box.x2 - box.x1) * (box.y2 - box.y1), "iscrowd": 0, "score": box.score,
        })
        ann_id += 1
      img_id += 1
      print(f"{clip['camera']} {fname} total_images={len(images)}")
  coco = {
    "images": images,
    "annotations": annotations,
    "categories": [{"id": 1, "name": "person"}, {"id": 3, "name": "car"}, {"id": 4, "name": "motorcycle"}],
    "info": {"source": "owner_teslacam", "teacher": "google/owlv2-base-patch16-ensemble"},
  }
  with open(os.path.join(out_dir, "train.json"), "w") as f:
    json.dump(coco, f)
  return coco


def maybe_finetune(data_dir: str, ckpt: str, yolox_root: str, epochs: int, batch: int, device: str, out_ckpt: str) -> None:
  repo = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
  sys.path.insert(0, repo)
  sys.path.insert(0, yolox_root)
  from tools.heliora_side_det.finetune_yolox import CocoDetDataset, load_yolox_nano
  import numpy as np
  import torch
  from torch.utils.data import DataLoader

  model, _ = load_yolox_nano(ckpt, yolox_root)
  if device.startswith("cuda") and torch.cuda.is_available():
    model = model.cuda()
  model.train()
  ds = CocoDetDataset(data_dir, os.path.join(data_dir, "train.json"))
  loader = DataLoader(ds, batch_size=batch, shuffle=True, num_workers=2, drop_last=True)
  opt = torch.optim.AdamW(model.parameters(), lr=8e-5, weight_decay=5e-4)
  for epoch in range(epochs):
    losses = []
    for imgs, targets in loader:
      if device.startswith("cuda") and torch.cuda.is_available():
        imgs, targets = imgs.cuda(), targets.cuda()
      opt.zero_grad()
      out = model(imgs, targets)
      loss = out["total_loss"] if isinstance(out, dict) else out
      loss.backward()
      opt.step()
      losses.append(float(loss.detach()))
    print(f"owner finetune epoch {epoch+1}/{epochs} loss={np.mean(losses) if losses else 0:.4f}")
  os.makedirs(os.path.dirname(out_ckpt) or ".", exist_ok=True)
  torch.save({"model": model.state_dict(), "source": "owner_teslacam"}, out_ckpt)
  print("saved", out_ckpt)


def main() -> int:
  p = argparse.ArgumentParser(description="Pseudo-label owner TeslaCam footage and fine-tune YOLOX-Nano")
  p.add_argument("--teslacam", required=True, help="Path to TeslaCam folder or USB root containing TeslaCam/")
  p.add_argument("--out", required=True, help="Output dataset / checkpoint directory")
  p.add_argument("--teacher-dir", default="google/owlv2-base-patch16-ensemble")
  p.add_argument("--stride", type=int, default=12, help="Keep every Nth frame")
  p.add_argument("--max-frames-per-clip", type=int, default=20)
  p.add_argument("--cameras", default="left_repeater,right_repeater,left_pillar,right_pillar,back")
  p.add_argument("--finetune", action="store_true")
  p.add_argument("--ckpt", default="/tmp/heliora_models/yolox_nano.pth")
  p.add_argument("--yolox-root", default="/tmp/yolox/YOLOX")
  p.add_argument("--epochs", type=int, default=6)
  p.add_argument("--batch", type=int, default=8)
  p.add_argument("--device", default="cuda")
  p.add_argument("--out-ckpt", default="")
  args = p.parse_args()

  clips = discover_teslacam(args.teslacam)
  wanted = {c.strip() for c in args.cameras.split(",") if c.strip()}
  clips = [c for c in clips if c["camera"] in wanted]
  if not clips:
    print("No TeslaCam clips found. Expected TeslaCam/SavedClips|SentryClips|RecentClips/<ts>/<ts>-<camera>.mp4", file=sys.stderr)
    return 2
  print(f"found {len(clips)} clips")
  teacher = Owlv2Teacher(args.teacher_dir)
  os.makedirs(args.out, exist_ok=True)
  coco = build_dataset(clips, args.out, teacher, args.stride, args.max_frames_per_clip)
  print(f"labelled {len(coco['images'])} frames, {len(coco['annotations'])} boxes")
  if args.finetune:
    out_ckpt = args.out_ckpt or os.path.join(args.out, "heliora_yolox_nano_owner.pth")
    maybe_finetune(args.out, args.ckpt, args.yolox_root, args.epochs, args.batch, args.device, out_ckpt)
  return 0


if __name__ == "__main__":
  raise SystemExit(main())
