#!/usr/bin/env python3
"""Fine-tune Megvii YOLOX from official COCO weights (Apache-2.0).

This script never trains from scratch. Default start is YOLOX-S:
  https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/yolox_s.pth
  SHA-256 f55ded7181e1b0c13285c56e7790b8f0e8f8db590fe4edb37f0b7f345c913a30

YOLOX-Nano remains available for a smaller export. The COCO classification
heads are replaced for the 32 UAE sign classes; pretrained backbone, FPN,
regression and objectness weights are kept.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from openpilot.selfdrive.heliora.uae_signs import UAE_SIGN_CLASSES

YOLOX_URL = "https://github.com/Megvii-BaseDetection/YOLOX.git"
ARCH_WEIGHTS = {
  "yolox-nano": {
    "url": "https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/yolox_nano.pth",
    "sha256": "cd28f55fbbc1829f99d9ac9b38a16d259a22889739c8728ea877610201feff7b",
    "name": "YOLOX-Nano COCO (Megvii, Apache-2.0, release 0.1.1rc0)",
    "file": "yolox_nano.pth",
  },
  "yolox-s": {
    "url": "https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/yolox_s.pth",
    "sha256": "f55ded7181e1b0c13285c56e7790b8f0e8f8db590fe4edb37f0b7f345c913a30",
    "name": "YOLOX-S COCO (Megvii, Apache-2.0, release 0.1.1rc0)",
    "file": "yolox_s.pth",
  },
}
WEIGHTS_URL = ARCH_WEIGHTS["yolox-s"]["url"]
WEIGHTS_SHA256 = ARCH_WEIGHTS["yolox-s"]["sha256"]
PRETRAINED_NAME = ARCH_WEIGHTS["yolox-s"]["name"]


def ensure_yolox(root: Path) -> Path:
  if (root / "yolox").is_dir():
    return root
  root.parent.mkdir(parents=True, exist_ok=True)
  subprocess.check_call(["git", "clone", "--depth", "1", YOLOX_URL, str(root)])
  return root


def ensure_weights(path: Path, arch: str = "yolox-s") -> Path:
  import hashlib
  import urllib.request
  spec = ARCH_WEIGHTS[arch]
  path.parent.mkdir(parents=True, exist_ok=True)
  if not path.exists():
    urllib.request.urlretrieve(spec["url"], path)
  digest = hashlib.sha256(path.read_bytes()).hexdigest()
  if digest != spec["sha256"]:
    raise RuntimeError(f"{arch} weights hash mismatch: {digest}")
  return path


def letterbox_bgr(rgb: np.ndarray, size: int) -> tuple[np.ndarray, float, int, int]:
  """Centered letterbox matching UAESignDetector, returned as BGR float32 0-255."""
  h, w = rgb.shape[:2]
  scale = min(size / max(h, 1), size / max(w, 1))
  nw, nh = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
  import cv2
  resized = cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_LINEAR)
  canvas = np.full((size, size, 3), 114, dtype=np.uint8)
  pad_x = (size - nw) // 2
  pad_y = (size - nh) // 2
  canvas[pad_y:pad_y + nh, pad_x:pad_x + nw] = resized
  bgr = canvas[:, :, ::-1].astype(np.float32)
  chw = np.transpose(bgr, (2, 0, 1))
  return chw, scale, pad_x, pad_y


class YoloXDataset(Dataset):
  def __init__(self, root: Path, split: str, img_size: int = 416, max_labels: int = 50):
    self.img_dir = root / "images" / split
    self.lbl_dir = root / "labels" / split
    self.paths = sorted(self.img_dir.glob("*.jpg"))
    self.img_size = img_size
    self.max_labels = max_labels

  def __len__(self) -> int:
    return len(self.paths)

  def __getitem__(self, idx: int):
    path = self.paths[idx]
    rgb = np.asarray(Image.open(path).convert("RGB"))
    h0, w0 = rgb.shape[:2]
    chw, scale, pad_x, pad_y = letterbox_bgr(rgb, self.img_size)
    labels = np.zeros((self.max_labels, 5), dtype=np.float32)
    lbl = self.lbl_dir / (path.stem + ".txt")
    n = 0
    if lbl.exists():
      for line in lbl.read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if len(parts) != 5 or n >= self.max_labels:
          continue
        cls, cx, cy, bw, bh = parts
        cx_px = float(cx) * w0 * scale + pad_x
        cy_px = float(cy) * h0 * scale + pad_y
        bw_px = float(bw) * w0 * scale
        bh_px = float(bh) * h0 * scale
        labels[n] = (int(cls), cx_px, cy_px, bw_px, bh_px)
        n += 1
    return torch.from_numpy(chw), torch.from_numpy(labels)


def build_finetune_model(
  yolox_root: Path,
  weights: Path,
  num_classes: int,
  device: torch.device,
  arch: str = "yolox-s",
):
  if str(yolox_root) not in sys.path:
    sys.path.insert(0, str(yolox_root))
  from yolox.exp import get_exp

  exp = get_exp(None, arch)
  exp.num_classes = num_classes
  model = exp.get_model()
  ckpt = torch.load(str(weights), map_location="cpu")
  pretrained = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
  current = model.state_dict()
  loaded, skipped = 0, 0
  for key, tensor in pretrained.items():
    if key in current and current[key].shape == tensor.shape:
      current[key] = tensor
      loaded += 1
    else:
      skipped += 1
  model.load_state_dict(current)
  model.to(device)
  return model, {
    "tensors_loaded": loaded,
    "tensors_skipped": skipped,
    "pretrained": ARCH_WEIGHTS[arch]["name"],
    "arch": arch,
  }


class ExportWrapper(torch.nn.Module):
  """RGB 0-1 NCHW -> YOLO-style [1, 4+nc, N] with scores = obj * cls."""

  def __init__(self, model: torch.nn.Module):
    super().__init__()
    self.model = model

  def forward(self, images: torch.Tensor) -> torch.Tensor:
    bgr = images[:, [2, 1, 0], :, :] * 255.0
    pred = self.model(bgr)  # [B, N, 5+C] decoded cxcywh + obj + cls
    boxes = pred[..., :4]
    scores = pred[..., 4:5] * pred[..., 5:]
    packed = torch.cat((boxes, scores), dim=-1)
    return packed.permute(0, 2, 1).contiguous()


def finetune(
  data_dir: Path,
  out_dir: Path,
  yolox_root: Path,
  weights: Path,
  epochs: int = 8,
  batch_size: int = 8,
  img_size: int = 416,
  lr: float = 1e-3,
  resume: Path | None = None,
  arch: str = "yolox-s",
  freeze_backbone_epochs: int = 0,
) -> dict:
  out_dir.mkdir(parents=True, exist_ok=True)
  device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
  torch.set_num_threads(max(1, os.cpu_count() or 1))
  model, load_info = build_finetune_model(yolox_root, weights, len(UAE_SIGN_CLASSES), device, arch=arch)
  if resume is not None and Path(resume).exists():
    prev = torch.load(str(resume), map_location="cpu")
    model.load_state_dict(prev["model"])
    load_info["resumed_from"] = str(resume)
    print(f"resumed fine-tune from {resume}", flush=True)
  train_ds = YoloXDataset(data_dir, "train", img_size)
  val_ds = YoloXDataset(data_dir, "val", img_size)
  train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0)
  val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0)

  # Fine-tune: keep pretrained features, use a smaller LR on the backbone.
  backbone_params, head_params = [], []
  for name, param in model.named_parameters():
    (backbone_params if name.startswith("backbone") else head_params).append(param)
  opt = torch.optim.AdamW(
    [{"params": backbone_params, "lr": lr * 0.1}, {"params": head_params, "lr": lr}],
    weight_decay=5e-4,
  )

  history = []
  for epoch in range(epochs):
    freeze = epoch < freeze_backbone_epochs
    for name, param in model.named_parameters():
      if name.startswith("backbone"):
        param.requires_grad = not freeze
    model.train()
    # YOLOX head uses labels only in train mode
    running, steps = 0.0, 0
    for imgs, targets in train_loader:
      imgs = imgs.to(device)
      targets = targets.to(device)
      opt.zero_grad(set_to_none=True)
      outputs = model(imgs, targets)
      loss = outputs["total_loss"]
      loss.backward()
      opt.step()
      running += float(loss.item())
      steps += 1
    model.eval()
    # val loss still needs train-mode head; run a short no-grad train forward
    model.train()
    val_running, val_steps = 0.0, 0
    with torch.no_grad():
      for imgs, targets in val_loader:
        outputs = model(imgs.to(device), targets.to(device))
        val_running += float(outputs["total_loss"].item())
        val_steps += 1
    rec = {
      "epoch": epoch + 1,
      "train_loss": running / max(steps, 1),
      "val_loss": val_running / max(val_steps, 1),
      "backbone_frozen": freeze,
    }
    history.append(rec)
    print(json.dumps(rec), flush=True)

  ckpt_path = out_dir / f"heliora_uae_{arch.replace('-', '_')}.pt"
  torch.save({
    "model": model.state_dict(),
    "img_size": img_size,
    "classes": [c.value for c in UAE_SIGN_CLASSES],
    "pretrained": ARCH_WEIGHTS[arch]["name"],
    "weights_sha256": ARCH_WEIGHTS[arch]["sha256"],
    "arch": arch,
  }, ckpt_path)

  model.eval().cpu()
  wrapper = ExportWrapper(model).eval()
  dummy = torch.rand(1, 3, img_size, img_size)
  onnx_path = out_dir / "heliora_uae_signs.onnx"
  export_kwargs = dict(
    input_names=["images"],
    output_names=["detections"],
    opset_version=17,
    do_constant_folding=True,
  )
  try:
    torch.onnx.export(wrapper, dummy, str(onnx_path), dynamo=False, **export_kwargs)
  except TypeError:
    torch.onnx.export(wrapper, dummy, str(onnx_path), **export_kwargs)

  onnx_ok = False
  try:
    import onnx
    onnx.checker.check_model(onnx.load(str(onnx_path)))
    onnx_ok = True
  except Exception as exc:
    print("onnx check failed:", exc)

  report = {
    "pretrained": ARCH_WEIGHTS[arch]["name"],
    "weights_url": ARCH_WEIGHTS[arch]["url"],
    "weights_sha256": ARCH_WEIGHTS[arch]["sha256"],
    "arch": arch,
    "freeze_backbone_epochs": freeze_backbone_epochs,
    "licence": "Apache-2.0",
    "fine_tune_only": True,
    "load_info": load_info,
    "device": str(device),
    "epochs": epochs,
    "img_size": img_size,
    "train_images": len(train_ds),
    "val_images": len(val_ds),
    "history": history,
    "onnx_path": str(onnx_path),
    "onnx_bytes": onnx_path.stat().st_size if onnx_path.exists() else 0,
    "onnx_verified": onnx_ok,
  }
  (out_dir / "train_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
  return report


def main() -> None:
  ap = argparse.ArgumentParser(description="Fine-tune YOLOX COCO weights for UAE signs")
  ap.add_argument("--data-dir", type=Path, required=True)
  ap.add_argument("--out-dir", type=Path, default=Path("models/uae_signs"))
  ap.add_argument("--yolox-root", type=Path, default=Path("/tmp/YOLOX"))
  ap.add_argument("--arch", choices=sorted(ARCH_WEIGHTS), default="yolox-s")
  ap.add_argument("--weights", type=Path, default=None)
  ap.add_argument("--epochs", type=int, default=8)
  ap.add_argument("--batch-size", type=int, default=4)
  ap.add_argument("--img-size", type=int, default=416)
  ap.add_argument("--lr", type=float, default=1e-3)
  ap.add_argument("--freeze-backbone-epochs", type=int, default=2)
  ap.add_argument("--resume", type=Path, default=None)
  args = ap.parse_args()
  yolox_root = ensure_yolox(args.yolox_root)
  weights = args.weights or Path("/tmp/uae_signs_data/pretrained") / ARCH_WEIGHTS[args.arch]["file"]
  weights = ensure_weights(weights, args.arch)
  print(json.dumps(finetune(
    args.data_dir, args.out_dir, yolox_root, weights,
    args.epochs, args.batch_size, args.img_size, args.lr, resume=args.resume,
    arch=args.arch, freeze_backbone_epochs=args.freeze_backbone_epochs,
  ), indent=2))


if __name__ == "__main__":
  main()
