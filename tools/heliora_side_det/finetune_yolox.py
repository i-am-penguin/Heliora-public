#!/usr/bin/env python3
"""
Fine-tune YOLOX-Nano (Apache-2.0) on Heliora Tesla-rig frames.

Keeps the 80-class COCO head so pretrained vehicle/motorcycle/person channels
remain usable; only car/motorcycle/person labels are present in the sim set.
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset


class CocoDetDataset(Dataset):
  def __init__(self, root: str, ann_file: str, size: int = 416):
    import json
    self.root = root
    self.size = size
    with open(ann_file) as f:
      coco = json.load(f)
    self.images = coco["images"]
    self.by_img: dict[int, list] = {}
    for a in coco["annotations"]:
      self.by_img.setdefault(a["image_id"], []).append(a)
    self.img_dir = os.path.join(root, "images")

  def __len__(self) -> int:
    return len(self.images)

  def __getitem__(self, idx: int):
    import cv2
    info = self.images[idx]
    path = os.path.join(self.img_dir, info["file_name"])
    img = cv2.imread(path)
    if img is None:
      img = np.full((info["height"], info["width"], 3), 114, dtype=np.uint8)
    h, w = img.shape[:2]
    scale = min(self.size / h, self.size / w)
    nh, nw = int(round(h * scale)), int(round(w * scale))
    resized = cv2.resize(img, (nw, nh))
    canvas = np.full((self.size, self.size, 3), 114, dtype=np.uint8)
    canvas[:nh, :nw] = resized
    blob = torch.from_numpy(canvas.astype(np.float32).transpose(2, 0, 1))
    labels = []
    for a in self.by_img.get(info["id"], []):
      x, y, bw, bh = a["bbox"]
      # YOLOX train target: cls, cx, cy, w, h in input pixels
      cx = (x + bw / 2.0) * scale
      cy = (y + bh / 2.0) * scale
      labels.append([a["category_id"] - 1, cx, cy, bw * scale, bh * scale])
    if not labels:
      tgt = torch.zeros((1, 5))
    else:
      tgt = torch.tensor(labels, dtype=torch.float32)
      # pad to max 50
    max_n = 50
    pad = torch.zeros((max_n, 5))
    n = min(max_n, tgt.shape[0] if tgt.ndim == 2 else 0)
    if n:
      pad[:n] = tgt[:n]
    return blob, pad


def load_yolox_nano(ckpt: str, yolox_root: str):
  sys.path.insert(0, yolox_root)
  from yolox.exp import get_exp
  exp = get_exp(None, "yolox-nano")
  model = exp.get_model()
  ck = torch.load(ckpt, map_location="cpu")
  state = ck["model"] if isinstance(ck, dict) and "model" in ck else ck
  model.load_state_dict(state, strict=False)
  return model, exp


def main() -> int:
  p = argparse.ArgumentParser()
  p.add_argument("--data", default="/tmp/heliora_side_det_data")
  p.add_argument("--ckpt", default="/tmp/heliora_models/yolox_nano.pth")
  p.add_argument("--yolox-root", default="/tmp/yolox/YOLOX")
  p.add_argument("--epochs", type=int, default=4)
  p.add_argument("--batch", type=int, default=8)
  p.add_argument("--lr", type=float, default=1e-4)
  p.add_argument("--out", default="/tmp/heliora_models/heliora_yolox_nano.pth")
  args = p.parse_args()

  model, exp = load_yolox_nano(args.ckpt, args.yolox_root)
  model.train()
  ds = CocoDetDataset(args.data, os.path.join(args.data, "train.json"))
  loader = DataLoader(ds, batch_size=args.batch, shuffle=True, num_workers=0, drop_last=True)
  opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=5e-4)

  for epoch in range(args.epochs):
    losses = []
    for imgs, targets in loader:
      opt.zero_grad()
      # YOLOX forward in train mode expects (imgs, targets, labels?) 
      try:
        out = model(imgs, targets)
        loss = out["total_loss"] if isinstance(out, dict) else out
      except Exception:
        # Fallback: some YOLOX versions want targets as list
        out = model(imgs, [t for t in targets])
        loss = out["total_loss"] if isinstance(out, dict) else out
      loss.backward()
      torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
      opt.step()
      losses.append(float(loss.detach()))
    print(f"epoch {epoch+1}/{args.epochs} loss={np.mean(losses):.4f} n={len(losses)}")

  os.makedirs(os.path.dirname(args.out), exist_ok=True)
  torch.save({"model": model.state_dict(), "epochs": args.epochs}, args.out)
  print("saved", args.out)
  return 0


if __name__ == "__main__":
  raise SystemExit(main())
