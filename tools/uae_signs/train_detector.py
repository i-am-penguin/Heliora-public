#!/usr/bin/env python3
"""Deprecated from-scratch trainer. Do not use.

The shipped detector is fine-tuned from YOLOX-Nano COCO weights by
tools.uae_signs.finetune_yolox. This module remains only as a historical
CPU smoke path and must not be used to produce deployed weights.
"""
from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from openpilot.selfdrive.heliora.uae_signs import UAE_SIGN_CLASSES
from tools.uae_signs.tiny_detector import TinyUAEDetector, count_params


class YoloDetectDataset(Dataset):
  def __init__(self, root: Path, split: str, img_size: int = 320):
    self.img_dir = root / "images" / split
    self.lbl_dir = root / "labels" / split
    self.paths = sorted(self.img_dir.glob("*.jpg"))
    self.img_size = img_size

  def __len__(self) -> int:
    return len(self.paths)

  def __getitem__(self, idx: int):
    path = self.paths[idx]
    img = Image.open(path).convert("RGB")
    w0, h0 = img.size
    scale = min(self.img_size / max(w0, 1), self.img_size / max(h0, 1))
    nw, nh = max(1, int(round(w0 * scale))), max(1, int(round(h0 * scale)))
    img = img.resize((nw, nh), Image.Resampling.BILINEAR)
    canvas = Image.new("RGB", (self.img_size, self.img_size), (114, 114, 114))
    pad_x = (self.img_size - nw) // 2
    pad_y = (self.img_size - nh) // 2
    canvas.paste(img, (pad_x, pad_y))
    arr = np.asarray(canvas).astype(np.float32) / 255.0
    tensor = torch.from_numpy(arr).permute(2, 0, 1)
    labels = []
    lbl = self.lbl_dir / (path.stem + ".txt")
    if lbl.exists():
      for line in lbl.read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if len(parts) != 5:
          continue
        cls, cx, cy, bw, bh = parts
        cx_px = float(cx) * w0 * scale + pad_x
        cy_px = float(cy) * h0 * scale + pad_y
        bw_px = float(bw) * w0 * scale
        bh_px = float(bh) * h0 * scale
        labels.append([
          int(cls),
          cx_px / self.img_size,
          cy_px / self.img_size,
          bw_px / self.img_size,
          bh_px / self.img_size,
        ])
    target = torch.tensor(labels, dtype=torch.float32) if labels else torch.zeros((0, 5), dtype=torch.float32)
    return tensor, target


def collate(batch):
  imgs = torch.stack([b[0] for b in batch], 0)
  targets = [b[1] for b in batch]
  return imgs, targets


def compute_loss(raw_model: TinyUAEDetector, imgs: torch.Tensor, targets: list[torch.Tensor], img_size: int) -> torch.Tensor:
  """Run the backbone/head in training form (pre-decode) for a stable loss."""
  feat = raw_model.neck(raw_model.stem(imgs))
  pred = raw_model.head(feat)  # [B, 5+C, H, W]
  b, ch, h, w = pred.shape
  nc = raw_model.num_classes
  device = imgs.device
  obj_t = torch.zeros((b, h, w), device=device)
  box_t = torch.zeros((b, 4, h, w), device=device)
  cls_t = torch.zeros((b, nc, h, w), device=device)
  pos = torch.zeros((b, h, w), device=device)

  for i, tgt in enumerate(targets):
    if tgt.numel() == 0:
      continue
    for row in tgt:
      cls_id = int(row[0].item())
      cx, cy, bw, bh = [float(v) for v in row[1:]]
      gx = min(w - 1, max(0, int(cx * w)))
      gy = min(h - 1, max(0, int(cy * h)))
      obj_t[i, gy, gx] = 1.0
      pos[i, gy, gx] = 1.0
      # targets in cell offsets / log-size
      box_t[i, 0, gy, gx] = cx * w - gx
      box_t[i, 1, gy, gx] = cy * h - gy
      box_t[i, 2, gy, gx] = math.log(max(bw * img_size / ((img_size / w) * 4.0), 1e-3))
      box_t[i, 3, gy, gx] = math.log(max(bh * img_size / ((img_size / h) * 4.0), 1e-3))
      if 0 <= cls_id < nc:
        cls_t[i, cls_id, gy, gx] = 1.0

  bce = nn.BCEWithLogitsLoss(reduction="none")
  obj_loss = bce(pred[:, 4], obj_t)
  # down-weight easy negatives
  obj_loss = (obj_loss * (obj_t + 0.25 * (1.0 - obj_t))).mean()
  if pos.sum() > 0:
    xy_loss = nn.functional.mse_loss(pred[:, 0:2].sigmoid() * pos.unsqueeze(1), box_t[:, 0:2], reduction="sum") / pos.sum().clamp_min(1)
    wh_loss = nn.functional.smooth_l1_loss(pred[:, 2:4] * pos.unsqueeze(1), box_t[:, 2:4], reduction="sum") / pos.sum().clamp_min(1)
    cls_loss = bce(pred[:, 5:], cls_t)
    cls_loss = (cls_loss * pos.unsqueeze(1)).sum() / pos.sum().clamp_min(1)
  else:
    xy_loss = pred.sum() * 0
    wh_loss = pred.sum() * 0
    cls_loss = pred.sum() * 0
  return obj_loss * 1.0 + xy_loss * 2.0 + wh_loss * 1.5 + cls_loss * 4.0


@torch.no_grad()
def evaluate_loss(model, loader, img_size, device) -> float:
  model.eval()
  total, n = 0.0, 0
  for imgs, targets in loader:
    imgs = imgs.to(device)
    loss = compute_loss(model, imgs, targets, img_size)
    total += float(loss.item())
    n += 1
  return total / max(n, 1)


def train(
  data_dir: Path,
  out_dir: Path,
  epochs: int = 12,
  batch_size: int = 16,
  img_size: int = 320,
  lr: float = 2e-3,
  seed: int = 0,
  resume: Path | None = None,
) -> dict:
  random.seed(seed)
  np.random.seed(seed)
  torch.manual_seed(seed)
  out_dir.mkdir(parents=True, exist_ok=True)
  device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
  train_ds = YoloDetectDataset(data_dir, "train", img_size)
  val_ds = YoloDetectDataset(data_dir, "val", img_size)
  train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0, collate_fn=collate)
  val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0, collate_fn=collate)

  model = TinyUAEDetector().to(device)
  if resume is not None and Path(resume).exists():
    ckpt = torch.load(str(resume), map_location=device)
    model.load_state_dict(ckpt["model"])
    print(f"resumed from {resume}", flush=True)
  opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
  sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs))

  history = []
  for epoch in range(epochs):
    model.train()
    running, steps = 0.0, 0
    for imgs, targets in train_loader:
      imgs = imgs.to(device)
      opt.zero_grad(set_to_none=True)
      loss = compute_loss(model, imgs, targets, img_size)
      loss.backward()
      nn.utils.clip_grad_norm_(model.parameters(), 5.0)
      opt.step()
      running += float(loss.item())
      steps += 1
    sched.step()
    val_loss = evaluate_loss(model, val_loader, img_size, device)
    rec = {"epoch": epoch + 1, "train_loss": running / max(steps, 1), "val_loss": val_loss}
    history.append(rec)
    print(json.dumps(rec), flush=True)

  ckpt = out_dir / "heliora_uae_signs.pt"
  torch.save({"model": model.state_dict(), "img_size": img_size, "classes": [c.value for c in UAE_SIGN_CLASSES]}, ckpt)

  model.eval().cpu()
  dummy = torch.randn(1, 3, img_size, img_size)
  onnx_path = out_dir / "heliora_uae_signs.onnx"
  export_kwargs = dict(
    input_names=["images"],
    output_names=["detections"],
    opset_version=17,
    do_constant_folding=True,
  )
  try:
    torch.onnx.export(model, dummy, str(onnx_path), dynamo=False, **export_kwargs)
  except TypeError:
    torch.onnx.export(model, dummy, str(onnx_path), **export_kwargs)

  onnx_ok = False
  try:
    import onnx
    onnx.checker.check_model(onnx.load(str(onnx_path)))
    onnx_ok = True
  except Exception as exc:
    print("onnx check failed:", exc)

  report = {
    "device": str(device),
    "epochs": epochs,
    "img_size": img_size,
    "params": count_params(model),
    "train_images": len(train_ds),
    "val_images": len(val_ds),
    "history": history,
    "onnx_path": str(onnx_path),
    "onnx_bytes": onnx_path.stat().st_size if onnx_path.exists() else 0,
    "onnx_verified": onnx_ok,
    "ckpt": str(ckpt),
  }
  (out_dir / "train_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
  return report


def main() -> None:
  ap = argparse.ArgumentParser()
  ap.add_argument("--data-dir", type=Path, required=True)
  ap.add_argument("--out-dir", type=Path, default=Path("models/uae_signs"))
  ap.add_argument("--epochs", type=int, default=12)
  ap.add_argument("--batch-size", type=int, default=16)
  ap.add_argument("--img-size", type=int, default=320)
  ap.add_argument("--lr", type=float, default=2e-3)
  ap.add_argument("--resume", type=Path, default=None)
  args = ap.parse_args()
  print(json.dumps(train(args.data_dir, args.out_dir, args.epochs, args.batch_size, args.img_size, args.lr, resume=args.resume), indent=2))


if __name__ == "__main__":
  raise SystemExit("Refusing from-scratch training. Use tools.uae_signs.finetune_yolox.")
