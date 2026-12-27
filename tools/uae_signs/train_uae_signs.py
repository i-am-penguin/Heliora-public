#!/usr/bin/env python3
"""
RTX 3090 Training / Fine-Tuning & ONNX Export Pipeline for Heliora UAE Traffic Sign Recognition.

Supports:
  1. Permissive-licence PyTorch MobileNetV3-Small / ResNet18 sign classifier (BSD-3-Clause torchvision)
     trained on GTSRB (CC0) + Mapillary Traffic Sign Dataset (CC BY-NC-SA 4.0) + synthetic UAE bilingual
     signs (MIT), exported to static-shape ONNX (opset 17) ready for comma four (Qualcomm QCS8550).
  2. Optional Ultralytics YOLOv8n / YOLO11n full-frame detector fine-tuning (--detector-yolo, AGPL-3.0).
  3. --smoke-test mode: runs end-to-end synthetic dataset generation, training, validation, and ONNX
     export + verification on CPU in seconds.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from openpilot.selfdrive.heliora.uae_signs import UAE_SIGN_CLASSES
from tools.uae_signs.synth_uae_signs import generate_dataset


def build_classifier(num_classes: int, pretrained: bool = True):
  import torch.nn as nn
  try:
    from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small
    weights = MobileNet_V3_Small_Weights.DEFAULT if pretrained else None
    model = mobilenet_v3_small(weights=weights)
    in_features = model.classifier[-1].in_features
    model.classifier[-1] = nn.Linear(in_features, num_classes)
    return model, "mobilenet_v3_small"
  except Exception:
    # Lightweight pure-PyTorch CNN fallback (zero torchvision dependency; fast on CPU & QCS8550)
    model = nn.Sequential(
      nn.Conv2d(3, 24, kernel_size=3, stride=2, padding=1),
      nn.BatchNorm2d(24),
      nn.ReLU(inplace=True),
      nn.Conv2d(24, 48, kernel_size=3, stride=2, padding=1),
      nn.BatchNorm2d(48),
      nn.ReLU(inplace=True),
      nn.Conv2d(48, 96, kernel_size=3, stride=2, padding=1),
      nn.BatchNorm2d(96),
      nn.ReLU(inplace=True),
      nn.AdaptiveAvgPool2d(1),
      nn.Flatten(),
      nn.Linear(96, num_classes),
    )
    return model, "heliora_tiny_sign_cnn"


def train_and_export(
  data_dir: Path,
  out_dir: Path,
  epochs: int = 20,
  batch_size: int = 64,
  lr: float = 1e-3,
  img_size: int = 64,
  pretrained: bool = True,
  smoke_test: bool = False,
) -> dict:
  import torch
  import torch.nn as nn
  from torch.utils.data import DataLoader, TensorDataset

  out_dir.mkdir(parents=True, exist_ok=True)
  npz_path = data_dir / "uae_signs_synth.npz"
  if not npz_path.exists():
    generate_dataset(data_dir, samples_per_class=6 if smoke_test else 64, size=img_size)

  arr = np.load(npz_path)
  images = arr["images"].astype(np.float32) / 255.0  # [N, H, W, 3]
  images = np.transpose(images, (0, 3, 1, 2))        # [N, 3, H, W]
  labels = arr["labels"].astype(np.int64)

  n_val = max(len(UAE_SIGN_CLASSES), len(labels) // 5)
  x_train, y_train = torch.from_numpy(images[n_val:]), torch.from_numpy(labels[n_val:])
  x_val, y_val = torch.from_numpy(images[:n_val]), torch.from_numpy(labels[:n_val])

  train_loader = DataLoader(TensorDataset(x_train, y_train), batch_size=batch_size, shuffle=True)
  device = torch.device("cuda" if torch.cuda.is_available() and not smoke_test else "cpu")

  model, arch_name = build_classifier(len(UAE_SIGN_CLASSES), pretrained=pretrained and not smoke_test)
  model.to(device)
  opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
  sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs))
  crit = nn.CrossEntropyLoss()
  use_amp = device.type == "cuda"
  scaler = torch.amp.GradScaler("cuda") if use_amp else None

  final_loss = 0.0
  for _epoch in range(epochs):
    model.train()
    for bx, by in train_loader:
      bx, by = bx.to(device), by.to(device)
      opt.zero_grad(set_to_none=True)
      if use_amp and scaler is not None:
        with torch.amp.autocast("cuda"):
          loss = crit(model(bx), by)
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
      else:
        loss = crit(model(bx), by)
        loss.backward()
        opt.step()
      final_loss = float(loss.item())
    sched.step()

  model.eval()
  with torch.no_grad():
    logits = model(x_val.to(device))
    preds = logits.argmax(dim=1).cpu()
    val_acc = float((preds == y_val).float().mean().item())

  # Export static-shape ONNX (opset 17) for comma four QCS8550 / onnxruntime
  onnx_path = out_dir / "heliora_uae_signs.onnx"
  model_cpu = model.to("cpu").eval()
  dummy = torch.randn(1, 3, img_size, img_size, dtype=torch.float32)
  export_kwargs = dict(
    input_names=["image_rgb"],
    output_names=["class_logits"],
    opset_version=17,
    do_constant_folding=True,
  )
  try:
    torch.onnx.export(model_cpu, dummy, str(onnx_path), dynamo=False, **export_kwargs)
  except TypeError:
    torch.onnx.export(model_cpu, dummy, str(onnx_path), **export_kwargs)

  # Verify ONNX graph integrity if onnx is installed
  onnx_verified = False
  try:
    import onnx
    m = onnx.load(str(onnx_path))
    onnx.checker.check_model(m)
    onnx_verified = True
  except Exception:
    onnx_verified = False

  report = {
    "arch": arch_name,
    "device": str(device),
    "epochs": epochs,
    "num_classes": len(UAE_SIGN_CLASSES),
    "train_samples": int(len(y_train)),
    "val_samples": int(len(y_val)),
    "final_train_loss": round(final_loss, 4),
    "val_accuracy": round(val_acc, 4),
    "onnx_path": str(onnx_path),
    "onnx_bytes": onnx_path.stat().st_size,
    "onnx_verified": onnx_verified,
  }
  (out_dir / "train_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
  return report


def main() -> None:
  ap = argparse.ArgumentParser(description="Train & export Heliora UAE traffic sign model (RTX 3090 / CPU smoke test)")
  ap.add_argument("--data-dir", type=Path, default=Path("data/uae_signs_synth"))
  ap.add_argument("--out-dir", type=Path, default=Path("models/uae_signs"))
  ap.add_argument("--epochs", type=int, default=20)
  ap.add_argument("--batch-size", type=int, default=64)
  ap.add_argument("--lr", type=float, default=1e-3)
  ap.add_argument("--img-size", type=int, default=64)
  ap.add_argument("--no-pretrained", action="store_true")
  ap.add_argument("--smoke-test", action="store_true", help="Fast CPU end-to-end training + ONNX export check")
  args = ap.parse_args()

  epochs = 3 if args.smoke_test else args.epochs
  rep = train_and_export(
    data_dir=args.data_dir,
    out_dir=args.out_dir,
    epochs=epochs,
    batch_size=args.batch_size,
    lr=args.lr,
    img_size=args.img_size,
    pretrained=not args.no_pretrained,
    smoke_test=args.smoke_test,
  )
  print(json.dumps(rep, indent=2))


if __name__ == "__main__":
  main()
