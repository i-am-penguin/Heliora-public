#!/usr/bin/env python3
"""Fine-tune YOLOX (Apache-2.0) for the road object detector: people far away. See README.md.

Every sample is a 640x256 picture at the scale the car sees, because detectord cuts its views out of the camera at a fixed
number of pixels per degree. Debris is left to the original YOLOX-Nano, which is exported next to the fine-tuned model.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import sys
import time
from pathlib import Path

import cv2
import numpy as np

VIEW_W, VIEW_H = 640, 256
FOCAL_PX = 1141.5  # comma four road camera
PERSON = 0
MIN_BOX_PX = 5.0
MAX_BOXES = 50
DRIVES = 0.7  # of the samples. The others are photos, 1 to 10 in one view
GRIDS = ((1, 1), (2, 1), (3, 1), (3, 2), (5, 2))


def warp(image: np.ndarray, scale: float, left: float, top: float, size: tuple[int, int] = (VIEW_W, VIEW_H)) -> np.ndarray:
  """The view whose corner is at (left, top) of the image, with ``scale`` view pixels per image pixel."""
  if scale < 0.75:
    image = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    m = np.array([[1.0, 0.0, -left * scale], [0.0, 1.0, -top * scale]])
  else:
    m = np.array([[scale, 0.0, -left * scale], [0.0, scale, -top * scale]])
  return cv2.warpAffine(image, m, size, borderValue=(114, 114, 114))


def keep_labelled(view: np.ndarray, boxes: np.ndarray, scale: float, left: float, top: float) -> np.ndarray:
  """The boxes (class, x1, y1, x2, y2) as they are in the view. What is there without a usable box becomes grey, so that it is
  not learned as background: crowds, things that are mostly outside or tiny."""
  if not len(boxes):
    return boxes
  full = (boxes - np.array([0, left, top, left, top], np.float32)) * np.array([1, scale, scale, scale, scale], np.float32)
  seen = full.copy()
  seen[:, [1, 3]] = seen[:, [1, 3]].clip(0, view.shape[1])
  seen[:, [2, 4]] = seen[:, [2, 4]].clip(0, view.shape[0])
  w, h = seen[:, 3] - seen[:, 1], seen[:, 4] - seen[:, 2]
  share = w * h / np.maximum((full[:, 3] - full[:, 1]) * (full[:, 4] - full[:, 2]), 1e-6)
  good = (share > 0.35) & (h >= MIN_BOX_PX) & (w >= 2.5) & (seen[:, 0] >= 0)
  out = seen[good]
  for _, x1, y1, x2, y2 in seen[~good & (w > 0) & (h >= 3)]:
    if not np.any((out[:, 1] < x2) & (out[:, 3] > x1) & (out[:, 2] < y2) & (out[:, 4] > y1)):
      view[int(y1):math.ceil(y2), int(x1):math.ceil(x2)] = 114
  return out


def photometric(image: np.ndarray, rng: np.random.Generator) -> np.ndarray:
  out = image.astype(np.float32)
  if rng.random() < 0.2:  # night: dim, noisy, with a pool of headlight on the road
    yy, xx = np.mgrid[0:VIEW_H, 0:VIEW_W].astype(np.float32)
    pool = np.exp(-(((xx / VIEW_W - rng.uniform(0.4, 0.6)) / 0.3) ** 2 + ((yy / VIEW_H - rng.uniform(0.6, 1.0)) / 0.4) ** 2))
    out *= (rng.uniform(0.15, 0.4) + rng.uniform(0.3, 0.8) * pool)[..., None]
    out += rng.normal(0, rng.uniform(1, 7), out.shape)
  else:
    out = (out - 114) * rng.uniform(0.7, 1.3) + 114 * rng.uniform(0.6, 1.4)
    out *= rng.uniform(0.9, 1.1, 3).astype(np.float32)
    if rng.random() < 0.3:
      out += rng.normal(0, rng.uniform(1, 5), out.shape)
  out = np.clip(out, 0, 255).astype(np.uint8)
  if rng.random() < 0.2:
    out = cv2.GaussianBlur(out, (3, 3), 0)
  return out


class Samples:
  """Reads what prepare_data.py wrote: data.json with pictures and boxes."""

  def __init__(self, root: Path, length: int, seed: int) -> None:
    data = json.loads((root / "data.json").read_text())
    self.root, self.length, self.seed = root, length, seed
    self.rows = {kind: [r for r in data if r["kind"] == kind and r["split"] == "train"] for kind in ("drive", "coco")}
    # People and cyclists are what this is for, so show the streets that have them more often.
    people = [1 + min(6, sum(b[0] in (0, 1, 3) for b in r["boxes"])) for r in self.rows["drive"]]
    self.drive_p = np.array(people) / sum(people)

  def __len__(self) -> int:
    return self.length

  def __getitem__(self, index: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng((self.seed, index))
    view, boxes = self._drive(rng) if rng.random() < DRIVES else self._photos(rng)
    if rng.random() < 0.5:
      view, boxes = view[:, ::-1].copy(), boxes.copy()
      boxes[:, [1, 3]] = VIEW_W - boxes[:, [3, 1]]
    target = np.zeros((MAX_BOXES, 5), np.float32)
    boxes = boxes[np.argsort(boxes[:, 2] - boxes[:, 4])][:MAX_BOXES]
    target[:len(boxes)] = np.stack([boxes[:, 0], (boxes[:, 1] + boxes[:, 3]) / 2, (boxes[:, 2] + boxes[:, 4]) / 2,
                                    boxes[:, 3] - boxes[:, 1], boxes[:, 4] - boxes[:, 2]], 1)
    return photometric(view, rng).transpose(2, 0, 1).copy(), target

  def _read(self, row: dict) -> tuple[np.ndarray, np.ndarray]:
    return cv2.imread(str(self.root / row["file"])), np.array(row["boxes"], np.float32).reshape(-1, 5)

  def _drive(self, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    row = self.rows["drive"][rng.choice(len(self.drive_p), p=self.drive_p)]
    image, boxes = self._read(row)
    # The far view has one view pixel per camera pixel, the other two have 2.1 camera pixels per view pixel.
    step = rng.uniform(0.8, 1.3) if rng.random() < 0.65 else rng.uniform(1.7, 2.3)
    scale = FOCAL_PX / row["focal"] / step
    x, horizon = row["horizon"]
    left = x + rng.uniform(-1, 1) * max(0.0, 0.42 * image.shape[1] - VIEW_W / 2 / scale) - VIEW_W / 2 / scale
    above = 90 + rng.uniform(-15, 15)
    top = horizon - above / scale
    view = warp(image, scale, left, top)
    boxes = keep_labelled(view, boxes, scale, left, top)
    return view, boxes

  def _photos(self, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """A grid of photos."""
    cols, rows = GRIDS[rng.integers(len(GRIDS))]
    w, h = VIEW_W // cols, VIEW_H // rows
    view, found = np.full((VIEW_H, VIEW_W, 3), 114, np.uint8), [np.zeros((0, 5), np.float32)]
    for col in range(cols):
      for r in range(rows):
        image, boxes = self._read(self.rows["coco"][rng.integers(len(self.rows["coco"]))])
        scale = max(w / image.shape[1], h / image.shape[0]) * float(np.exp(rng.uniform(0.0, 0.7)))
        left = rng.uniform(0, max(0.0, image.shape[1] - w / scale))
        top = rng.uniform(0, max(0.0, image.shape[0] - h / scale))
        tile = warp(image, scale, left, top, (w, h))
        boxes = keep_labelled(tile, boxes, scale, left, top)
        view[r * h:(r + 1) * h, col * w:(col + 1) * w] = tile
        found.append(boxes + np.array([0, col * w, r * h, col * w, r * h], np.float32))
    return view, np.vstack(found)


def build(yolox_root: Path, size: str, weights: Path):
  import torch
  sys.path.insert(0, str(yolox_root))
  from yolox.exp import get_exp
  model = get_exp(None, f"yolox-{size}").get_model()
  state = torch.load(weights, map_location="cpu", weights_only=True)
  model.load_state_dict(state.get("model", state))
  return model


def export(road, original, out: Path) -> None:
  """One ONNX file with two outputs: "road" for road users, from the fine-tuned model, and "debris", from the original one."""
  import torch
  from yolox.models.network_blocks import SiLU
  from yolox.utils import replace_module

  class Both(torch.nn.Module):
    def __init__(self):
      super().__init__()
      self.nets = torch.nn.ModuleList(replace_module(copy.deepcopy(m).cpu().eval(), torch.nn.SiLU, SiLU) for m in (road, original))
      for net in self.nets:
        net.head.decode_in_inference = False

    def forward(self, images):
      # tinygrad can't compile a graph that ends in YOLOX's transpose, so undo it. ObjectNet turns the outputs back.
      return tuple(net(images).permute(0, 2, 1) for net in self.nets)

  out.parent.mkdir(parents=True, exist_ok=True)
  torch.onnx.export(Both().eval(), torch.zeros(1, 3, VIEW_H, VIEW_W), str(out), input_names=["images"], output_names=["road", "debris"],
                    opset_version=11, dynamo=False)


def main() -> None:
  import torch
  from torch.utils.data import DataLoader
  p = argparse.ArgumentParser(description=__doc__)
  p.add_argument("--data", type=Path, required=True)
  p.add_argument("--weights", type=Path, required=True)
  p.add_argument("--original", type=Path, required=True, help="yolox_nano.pth as Megvii published it, for debris")
  p.add_argument("--yolox-root", type=Path, required=True)
  p.add_argument("--out", type=Path, required=True, help="ONNX model. The checkpoint goes next to it, saved as training goes on")
  p.add_argument("--size", default="nano", choices=("nano", "tiny", "s"))
  p.add_argument("--export-only", action="store_true", help="write --out from --weights without training, for a before and after")
  p.add_argument("--samples", type=int, default=400_000)
  p.add_argument("--batch", type=int, default=64)
  p.add_argument("--lr", type=float, default=1e-3)
  p.add_argument("--workers", type=int, default=8)
  p.add_argument("--threads", type=int, default=0)
  p.add_argument("--seed", type=int, default=0)
  args = p.parse_args()

  cv2.setNumThreads(0)
  if args.threads:
    torch.set_num_threads(args.threads)
  torch.manual_seed(args.seed)
  device = "cuda" if torch.cuda.is_available() else "cpu"
  model = build(args.yolox_root, args.size, args.weights)
  original = build(args.yolox_root, "nano", args.original)
  if args.export_only:
    export(model, original, args.out)
    return
  model.to(device).train()
  ema = copy.deepcopy(model).eval()
  steps = args.samples // args.batch
  loader = DataLoader(Samples(args.data, steps * args.batch, args.seed), args.batch, num_workers=args.workers, pin_memory=device == "cuda")
  decay = [q for n, q in model.named_parameters() if q.ndim > 1]
  rest = [q for n, q in model.named_parameters() if q.ndim <= 1]
  opt = torch.optim.AdamW([{"params": decay, "weight_decay": 5e-4}, {"params": rest, "weight_decay": 0.0}], lr=args.lr)
  sched = torch.optim.lr_scheduler.OneCycleLR(opt, args.lr, total_steps=steps, pct_start=0.05)
  start, total = time.monotonic(), 0.0
  for step, (images, targets) in enumerate(loader, 1):
    loss = model(images.to(device).float(), targets.to(device))["total_loss"]
    opt.zero_grad()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
    opt.step()
    sched.step()
    keep = min(0.998, step / (step + 20))
    with torch.no_grad():
      for a, b in zip(ema.state_dict().values(), model.state_dict().values(), strict=True):
        a.copy_(a * keep + b * (1 - keep) if a.dtype.is_floating_point else b)
    total += float(loss.detach())
    if step % 50 == 0 or step == steps:
      print(f"step {step}/{steps} loss {total / (step % 50 or 50):.2f} {time.monotonic() - start:.0f} s", flush=True)
      total = 0.0
    if step % 200 == 0 or step == steps:
      torch.save({"model": ema.state_dict(), "size": args.size, "step": step}, args.out.with_suffix(".pth"))
  export(ema, original, args.out)


if __name__ == "__main__":
  main()
