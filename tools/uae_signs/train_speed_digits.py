#!/usr/bin/env python3
"""Fine-tune a pretrained MobileNetV3-Small crop classifier for UAE speed digits.

Starts from torchvision ImageNet weights (BSD-3-Clause). Never trains from scratch.
The classifier reads a detector crop and returns one of the posted UAE speeds.
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageEnhance, ImageFilter
from torch.utils.data import DataLoader, Dataset
from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small

from openpilot.selfdrive.heliora.uae_signs import UAESignClass
from tools.uae_signs.render_uae_signs import render_speed_limit

SPEEDS = (30, 40, 50, 60, 70, 80, 90, 100, 110, 120, 130, 140, 160)
SPEED_TO_IDX = {s: i for i, s in enumerate(SPEEDS)}
IDX_TO_SIGN = {
  0: UAESignClass.SPEED_30,
  1: UAESignClass.SPEED_40,
  2: UAESignClass.SPEED_50,
  3: UAESignClass.SPEED_60,
  4: UAESignClass.SPEED_70,
  5: UAESignClass.SPEED_80,
  6: UAESignClass.SPEED_90,
  7: UAESignClass.SPEED_100,
  8: UAESignClass.SPEED_110,
  9: UAESignClass.SPEED_120,
  10: UAESignClass.SPEED_130,
  11: UAESignClass.SPEED_140,
  12: UAESignClass.SPEED_160,
}

# GTSRB id -> km/h. Class 6 is the German end-of-limit sign and is not a posted speed.
GTSRB_SPEED = {0: 20, 1: 30, 2: 50, 3: 60, 4: 70, 5: 80, 7: 100, 8: 120}

PRETRAINED_NAME = "MobileNetV3-Small ImageNet (torchvision, BSD-3-Clause)"
INPUT_SIZE = 64


def _augment(img: Image.Image, rng: random.Random) -> Image.Image:
  if rng.random() < 0.5:
    img = ImageEnhance.Brightness(img).enhance(rng.uniform(0.45, 1.45))
  if rng.random() < 0.4:
    img = ImageEnhance.Contrast(img).enhance(rng.uniform(0.6, 1.5))
  if rng.random() < 0.35:
    img = img.filter(ImageFilter.GaussianBlur(radius=rng.uniform(0.2, 1.6)))
  if rng.random() < 0.25:
    arr = np.asarray(img).astype(np.float32)
    arr *= rng.uniform(0.25, 0.55)
    img = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))
  return img


def _to_tensor(img: Image.Image) -> torch.Tensor:
  img = img.convert("RGB").resize((INPUT_SIZE, INPUT_SIZE), Image.Resampling.BILINEAR)
  arr = np.asarray(img).astype(np.float32) / 255.0
  return torch.from_numpy(np.transpose(arr, (2, 0, 1)))


class CropDataset(Dataset):
  def __init__(self, items: list[tuple[Path | Image.Image, int]], train: bool):
    self.items = items
    self.train = train

  def __len__(self) -> int:
    return len(self.items)

  def __getitem__(self, idx: int):
    src, label = self.items[idx]
    img = src if isinstance(src, Image.Image) else Image.open(src).convert("RGB")
    if self.train:
      img = _augment(img, random.Random(idx * 997 + random.randint(0, 10_000)))
    return _to_tensor(img), label


def collect_gtsrb(root: Path, split: str) -> list[tuple[Path, int]]:
  items: list[tuple[Path, int]] = []
  if split == "train":
    base = root / "GTSRB" / "Final_Training" / "Images"
    if not base.exists():
      found = list(root.rglob("Final_Training/Images"))
      base = found[0] if found else base
  else:
    base = root / "GTSRB" / "Final_Test" / "Images"
    if not base.exists():
      found = list(root.rglob("Final_Test/Images"))
      base = found[0] if found else base
  if not base.exists():
    return items
  for cid, speed in GTSRB_SPEED.items():
    if speed not in SPEED_TO_IDX:
      continue
    folder = base / f"{cid:05d}"
    paths = sorted(folder.glob("*.ppm")) if folder.exists() else sorted(base.glob(f"{cid:05d}_*.ppm"))
    if split == "test" and not paths:
      # Official test images are flat files; labels live in GT-final_test.csv.
      continue
    for p in paths:
      items.append((p, SPEED_TO_IDX[speed]))
  if split == "test":
    gt = next(root.rglob("GT-final_test.csv"), None)
    if gt is not None:
      for line in gt.read_text(encoding="utf-8").splitlines()[1:]:
        parts = line.split(";")
        if len(parts) < 8:
          continue
        cid = int(parts[7])
        speed = GTSRB_SPEED.get(cid)
        if speed not in SPEED_TO_IDX:
          continue
        img = base / parts[0]
        if img.exists():
          items.append((img, SPEED_TO_IDX[speed]))
  return items


def collect_synthetic(n_per_speed: int, seed: int) -> list[tuple[Image.Image, int]]:
  rng = np.random.default_rng(seed)
  items: list[tuple[Image.Image, int]] = []
  for speed in SPEEDS:
    for _ in range(n_per_speed):
      bilingual = bool(rng.random() < 0.7)
      arabic_only = (not bilingual) and bool(rng.random() < 0.5)
      sign = render_speed_limit(speed, size=int(rng.integers(72, 180)), bilingual=bilingual, arabic_only=arabic_only)
      canvas = Image.new("RGB", (sign.size[0] + 16, sign.size[1] + 16), (
        int(rng.integers(40, 180)), int(rng.integers(40, 170)), int(rng.integers(40, 160)),
      ))
      canvas.paste(sign.convert("RGB"), (8, 8), sign.split()[-1] if sign.mode == "RGBA" else None)
      items.append((canvas, SPEED_TO_IDX[speed]))
  return items


def build_model(num_classes: int) -> torch.nn.Module:
  weights = MobileNet_V3_Small_Weights.IMAGENET1K_V1
  model = mobilenet_v3_small(weights=weights)
  in_features = model.classifier[-1].in_features
  model.classifier[-1] = torch.nn.Linear(in_features, num_classes)
  return model


@torch.no_grad()
def accuracy(model: torch.nn.Module, loader: DataLoader, device: torch.device) -> float:
  model.eval()
  correct = total = 0
  for imgs, labels in loader:
    pred = model(imgs.to(device)).argmax(dim=1).cpu()
    correct += int((pred == labels).sum())
    total += int(labels.numel())
  return correct / max(total, 1)


def export_onnx(model: torch.nn.Module, path: Path) -> bool:
  model.eval().cpu()
  dummy = torch.rand(1, 3, INPUT_SIZE, INPUT_SIZE)
  try:
    torch.onnx.export(
      model, dummy, str(path), input_names=["crops"], output_names=["logits"],
      opset_version=17, dynamo=False,
    )
  except TypeError:
    torch.onnx.export(model, dummy, str(path), input_names=["crops"], output_names=["logits"], opset_version=17)
  try:
    import onnx
    onnx.checker.check_model(onnx.load(str(path)))
    return True
  except Exception as exc:
    print("onnx check failed:", exc)
    return False


def main() -> None:
  ap = argparse.ArgumentParser()
  ap.add_argument("--gtsrb-dir", type=Path, default=Path("/tmp/uae_signs_data/extracted/gtsrb"))
  ap.add_argument("--out-dir", type=Path, default=Path("/tmp/uae_signs_data/models_digits"))
  ap.add_argument("--epochs", type=int, default=6)
  ap.add_argument("--batch-size", type=int, default=64)
  ap.add_argument("--synth-per-speed", type=int, default=80)
  args = ap.parse_args()

  gtsrb_train = collect_gtsrb(args.gtsrb_dir, "train")
  gtsrb_test = collect_gtsrb(args.gtsrb_dir, "test")
  synth = collect_synthetic(args.synth_per_speed, seed=7)
  # Hold out 15% of GTSRB train crops when the official test split is absent.
  rng = random.Random(0)
  rng.shuffle(gtsrb_train)
  rng.shuffle(synth)
  if not gtsrb_test:
    cut = max(1, int(0.15 * len(gtsrb_train)))
    gtsrb_test = gtsrb_train[:cut]
    gtsrb_train = gtsrb_train[cut:]
  synth_cut = max(1, int(0.2 * len(synth)))
  synth_val = synth[:synth_cut]
  synth_train = synth[synth_cut:]

  train_items = list(gtsrb_train) + list(synth_train)
  device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
  model = build_model(len(SPEEDS)).to(device)
  opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
  train_loader = DataLoader(CropDataset(train_items, train=True), batch_size=args.batch_size, shuffle=True, num_workers=0)
  gtsrb_loader = DataLoader(CropDataset(gtsrb_test, train=False), batch_size=args.batch_size, shuffle=False)
  synth_loader = DataLoader(CropDataset(synth_val, train=False), batch_size=args.batch_size, shuffle=False)

  history = []
  for epoch in range(args.epochs):
    model.train()
    running = steps = 0
    for imgs, labels in train_loader:
      opt.zero_grad(set_to_none=True)
      logits = model(imgs.to(device))
      loss = torch.nn.functional.cross_entropy(logits, labels.to(device))
      loss.backward()
      opt.step()
      running += float(loss.item())
      steps += 1
    rec = {
      "epoch": epoch + 1,
      "train_loss": running / max(steps, 1),
      "gtsrb_acc": round(accuracy(model, gtsrb_loader, device), 4),
      "uae_synth_acc": round(accuracy(model, synth_loader, device), 4),
    }
    history.append(rec)
    print(json.dumps(rec), flush=True)

  args.out_dir.mkdir(parents=True, exist_ok=True)
  onnx_path = args.out_dir / "heliora_uae_speed_digits.onnx"
  ok = export_onnx(model, onnx_path)
  report = {
    "pretrained": PRETRAINED_NAME,
    "fine_tune_only": True,
    "speeds": list(SPEEDS),
    "gtsrb_train": len(gtsrb_train),
    "gtsrb_test": len(gtsrb_test),
    "synth_train": len(synth_train),
    "synth_val": len(synth_val),
    "history": history,
    "onnx_path": str(onnx_path),
    "onnx_bytes": onnx_path.stat().st_size if onnx_path.exists() else 0,
    "onnx_verified": ok,
    "gtsrb_acc": history[-1]["gtsrb_acc"] if history else 0.0,
    "uae_synth_acc": history[-1]["uae_synth_acc"] if history else 0.0,
  }
  (args.out_dir / "digit_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
  print(json.dumps(report, indent=2))


if __name__ == "__main__":
  main()
