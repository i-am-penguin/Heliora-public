#!/usr/bin/env python3
"""Fine-tune YOLOX (Apache-2.0) for the road object detector: far-away people, camels and debris. See README.md.

The model keeps the 80 COCO classes and gets two more, camel and debris. Every sample is a 640x256 picture at the
scale the car sees, because detectord cuts its views out of the camera at a fixed number of pixels per degree.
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
CAMEL, DEBRIS = 80, 81
CLASSES = 82
PERSON = 0
LIKE_CAMEL, LIKE_DEBRIS = (17, 18, 19, 20, 23), (24, 26, 28)  # horse, sheep, cow, elephant, giraffe; backpack, handbag, suitcase
MIN_BOX_PX = 5.0
MAX_BOXES = 50
DRIVES = 0.6  # of the samples. The others are photos, 1 to 10 in one view
CAMELS = 0.35  # of the photos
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


class Pasted:
  """Cut-outs of real objects, put on the road at the size they have at some distance."""

  def __init__(self, folder: Path) -> None:
    whole = set((Path(__file__).parent / "whole_camels.txt").read_text().split())
    self.camels = [p for p in sorted(folder.glob("Camel_*.png")) if p.stem.split("_")[1] in whole]
    self.debris = [p for p in sorted(folder.glob("*.png")) if not p.name.startswith("Camel_")]

  def _cutout(self, camel: bool, rng: np.random.Generator) -> tuple[np.ndarray, float]:
    """The picture with its mask, and its height in meters."""
    if camel:
      return cv2.imread(str(self.camels[rng.integers(len(self.camels))]), cv2.IMREAD_UNCHANGED), rng.uniform(1.7, 2.4)
    if rng.random() < 0.2:
      return self._scrap(rng), rng.uniform(0.1, 0.5)
    cut = cv2.imread(str(self.debris[rng.integers(len(self.debris))]), cv2.IMREAD_UNCHANGED)
    if rng.random() < 0.4:  # lying on its side or upside down
      cut = np.rot90(cut, rng.integers(1, 4)).copy()
    longest = float(np.exp(rng.uniform(math.log(0.25), math.log(1.3))))
    return cut, longest * cut.shape[0] / max(cut.shape[:2])

  @staticmethod
  def _scrap(rng: np.random.Generator) -> np.ndarray:
    """Something without a name: a shred of tyre, a plank, a rock."""
    w, h = int(rng.integers(80, 300)), int(rng.integers(25, 130))
    angle = np.sort(rng.uniform(0, 2 * np.pi, rng.integers(5, 14)))
    radius = rng.uniform(0.45, 1.0, len(angle))
    points = np.stack([w / 2 * (1 + radius * np.cos(angle)), h / 2 * (1 + radius * np.sin(angle))], 1).astype(np.int32)
    mask = np.zeros((h, w), np.uint8)
    cv2.fillPoly(mask, [points], 255)
    color = np.array([[25, 25, 28], [60, 90, 130], [110, 115, 120], [200, 200, 205]][rng.integers(4)], np.float32)
    texture = cv2.resize(rng.normal(0, 1, (max(2, h // 8), max(2, w // 8), 1)).astype(np.float32), (w, h))[..., None]
    light = np.linspace(rng.uniform(1.0, 1.5), rng.uniform(0.4, 0.9), h)[:, None, None]
    return np.dstack([np.clip(color * light + 18 * texture, 0, 255).astype(np.uint8), mask])

  def add(self, view: np.ndarray, boxes: np.ndarray, focal: float, horizon: float, camera_height: float, camel: bool,
          rng: np.random.Generator) -> np.ndarray:
    for _ in range(8):
      distance = float(np.exp(rng.uniform(math.log(8), math.log(120 if camel else 75))))
      cut, height_m = self._cutout(camel, rng)
      h = height_m * focal / distance
      w = h * cut.shape[1] / cut.shape[0]
      bottom = horizon + camera_height * focal / distance + rng.normal(0, 1.5)
      center = VIEW_W / 2 + rng.uniform(-6.5, 6.5) * focal / distance
      x1, y1, x2, y2 = int(center - w / 2), int(bottom - h), int(center + w / 2), int(bottom)
      if x1 < 1 or y1 < 1 or x2 >= VIEW_W - 1 or y2 >= VIEW_H - 1 or y2 - y1 < MIN_BOX_PX or x2 - x1 < 4:
        continue
      if len(boxes) and np.any((boxes[:, 1] < x2 + 2) & (boxes[:, 3] > x1 - 2) & (boxes[:, 2] < y2 + 2) & (boxes[:, 4] > y1 - 2)):
        continue
      size = (x2 - x1, y2 - y1)
      cut = cv2.resize(cut, size, interpolation=cv2.INTER_AREA)
      if rng.random() < 0.5:
        cut = cut[:, ::-1]
      alpha = cv2.GaussianBlur(cut[..., 3], (3, 3), 0).astype(np.float32)[..., None] / 255 if min(size) > 6 else cut[..., 3:].astype(np.float32) / 255
      self._shadow(view, x1, y2, size, rng.uniform(0.0, 0.55))
      road = view[max(0, y2 - 2):y2 + 6, x1:x2].mean()
      color = cut[..., :3].astype(np.float32) * np.clip(road / 105 * rng.uniform(0.65, 1.35), 0.12, 1.6)
      region = view[y1:y2, x1:x2]
      region[:] = np.clip(alpha * color + (1 - alpha) * region, 0, 255)
      return np.vstack([boxes, [[CAMEL if camel else DEBRIS, x1, y1, x2, y2]]])
    return boxes

  @staticmethod
  def _shadow(view: np.ndarray, x1: int, bottom: int, size: tuple[int, int], strength: float) -> None:
    mask = np.zeros(view.shape[:2], np.float32)
    cv2.ellipse(mask, (x1 + size[0] // 2, bottom), (max(1, int(0.6 * size[0])), max(1, int(0.12 * size[0]))), 0, 0, 360, 1.0, -1)
    mask = cv2.GaussianBlur(mask, (5, 5), 0)[..., None]
    view[:] = (view * (1 - strength * mask)).astype(np.uint8)

  @staticmethod
  def stain(view: np.ndarray, focal: float, horizon: float, camera_height: float, rng: np.random.Generator) -> None:
    """Something flat, without a label: patched asphalt, oil, a manhole cover, a shadow, paint."""
    distance = float(np.exp(rng.uniform(math.log(7), math.log(50))))
    row = horizon + camera_height * focal / distance
    w = rng.uniform(0.4, 2.5) * focal / distance
    h = rng.uniform(0.4, 3.0) * camera_height * focal / distance ** 2
    if row >= VIEW_H or h < 1:
      return
    center = (int(VIEW_W / 2 + rng.uniform(-5, 5) * focal / distance), int(row))
    mask = np.zeros(view.shape[:2], np.float32)
    if rng.random() < 0.5:
      cv2.ellipse(mask, center, (max(1, int(w / 2)), max(1, int(h / 2))), 0, 0, 360, 1.0, -1)
    else:
      skew = rng.uniform(-0.5, 0.5) * w
      corners = [(-w / 2 + skew, -h / 2), (w / 2 + skew, -h / 2), (w / 2, h / 2), (-w / 2, h / 2)]
      cv2.fillPoly(mask, [np.array([(center[0] + a, center[1] + b) for a, b in corners], np.int32)], 1.0)
    mask = cv2.GaussianBlur(mask, (3, 3), 0)[..., None]
    gain = rng.uniform(0.3, 0.85) if rng.random() < 0.75 else rng.uniform(1.1, 1.6)
    view[:] = np.clip(view * (1 + (gain - 1) * mask), 0, 255).astype(np.uint8)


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
  """Reads what prepare_data.py wrote: data.json with pictures and boxes, and cutouts/."""

  def __init__(self, root: Path, length: int, seed: int) -> None:
    data = json.loads((root / "data.json").read_text())
    self.root, self.length, self.seed = root, length, seed
    self.rows = {kind: [r for r in data if r["kind"] == kind and r["split"] == "train"] for kind in ("drive", "coco", "camel")}
    # People and cyclists are what this is for, so show the streets that have them more often.
    people = [1 + min(6, sum(b[0] in (0, 1, 3) for b in r["boxes"])) for r in self.rows["drive"]]
    self.paste = Pasted(root / "cutouts")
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
    focal = row["focal"] * scale
    for _ in range(rng.integers(0, 3)):
      self.paste.stain(view, focal, above, row["height"], rng)
    for _ in range(rng.integers(1, 6)):
      boxes = self.paste.add(view, boxes, focal, above, row["height"], rng.random() < 0.3, rng)
    return view, boxes

  def _photos(self, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """A grid of photos. In a fine one, camels are as small as they are far down the road."""
    cols, rows = GRIDS[rng.integers(len(GRIDS))]
    w, h = VIEW_W // cols, VIEW_H // rows
    view, found = np.full((VIEW_H, VIEW_W, 3), 114, np.uint8), [np.zeros((0, 5), np.float32)]
    for col in range(cols):
      for r in range(rows):
        photos = self.rows["camel" if rng.random() < CAMELS else "coco"]
        image, boxes = self._read(photos[rng.integers(len(photos))])
        scale = max(w / image.shape[1], h / image.shape[0]) * float(np.exp(rng.uniform(0.0, 0.7)))
        left = rng.uniform(0, max(0.0, image.shape[1] - w / scale))
        top = rng.uniform(0, max(0.0, image.shape[0] - h / scale))
        tile = warp(image, scale, left, top, (w, h))
        boxes = keep_labelled(tile, boxes, scale, left, top)
        view[r * h:(r + 1) * h, col * w:(col + 1) * w] = tile
        found.append(boxes + np.array([0, col * w, r * h, col * w, r * h], np.float32))
    return view, np.vstack(found)


def build(yolox_root: Path, size: str, classes: int = CLASSES):
  sys.path.insert(0, str(yolox_root))
  from yolox.exp import get_exp
  exp = get_exp(None, f"yolox-{size}")
  exp.num_classes = classes
  return exp.get_model()


def load_weights(model, path: Path) -> None:
  """COCO weights fill the first 80 classes. The new ones start from the COCO classes that look most like them."""
  import torch
  state = torch.load(path, map_location="cpu", weights_only=True)
  state = state.get("model", state)
  for key in [k for k in state if "cls_preds" in k]:
    old = state[key]
    if old.shape[0] == 80:
      state[key] = torch.cat([old, old[list(LIKE_CAMEL)].mean(0, keepdim=True), old[list(LIKE_DEBRIS)].mean(0, keepdim=True)])
  model.load_state_dict(state)


def export(model, out: Path) -> None:
  import torch
  from yolox.models.network_blocks import SiLU
  from yolox.utils import replace_module
  model = replace_module(copy.deepcopy(model).cpu().eval(), torch.nn.SiLU, SiLU)
  model.head.decode_in_inference = False

  class ChannelsFirst(torch.nn.Module):
    """tinygrad can't compile a graph that ends in YOLOX's transpose, so undo it. ObjectNet turns the output back."""

    def __init__(self):
      super().__init__()
      self.model = model

    def forward(self, images):
      return self.model(images).permute(0, 2, 1)

  out.parent.mkdir(parents=True, exist_ok=True)
  torch.onnx.export(ChannelsFirst().eval(), torch.zeros(1, 3, VIEW_H, VIEW_W), str(out), input_names=["images"], output_names=["output"],
                    opset_version=11, dynamo=False)


def main() -> None:
  import torch
  from torch.utils.data import DataLoader
  p = argparse.ArgumentParser(description=__doc__)
  p.add_argument("--data", type=Path, required=True)
  p.add_argument("--weights", type=Path, required=True)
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
  model = build(args.yolox_root, args.size)
  load_weights(model, args.weights)
  if args.export_only:
    export(model, args.out)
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
  export(ema, args.out)


if __name__ == "__main__":
  main()
