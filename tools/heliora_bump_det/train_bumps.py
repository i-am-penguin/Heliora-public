#!/usr/bin/env python3
"""Fine-tune YOLOX-Nano (Apache-2.0) to find speed bumps. See README.md for the data, licences and release checks.

Every training sample is a 416x416 crop at the scale the car sees, because bumpd feeds the
model a native-resolution crop of the road camera instead of a shrunken full frame.
"""
from __future__ import annotations

import argparse
import re
import sys
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

SIZE = 416
# A 3.5 m wide lane is about 400 px wide at 10 m and 80 px at 50 m on the comma four road camera.
BUMP_WIDTH_PX = (80, 420)
EVAL_WIDTH_PX = {"40 m": 100, "28 m": 140, "20 m": 200}
MAX_SIDE = 1600
SCORE = 0.5


@dataclass
class Sample:
  name: str
  group: str  # images of the same scene, which must stay in one split
  subset: str
  image: np.ndarray
  boxes: np.ndarray  # xyxy pixels, one row per bump


def subset_of(name: str) -> str:
  """The Hugging Face set mixes three sources, recognisable by file name."""
  if name.startswith("VID"):
    return "night"
  if name.startswith("Copy of"):
    return "unmarked"
  return "marked"


def _dhash(image: np.ndarray) -> np.ndarray:
  small = cv2.resize(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), (9, 8), interpolation=cv2.INTER_AREA).astype(int)
  return (small[:, 1:] > small[:, :-1]).ravel()


def load_yolo_folder(root: Path) -> list[Sample]:
  """Read images/ and labels/ in YOLO format and group near-identical scenes."""
  samples: list[Sample] = []
  hashes: list[np.ndarray] = []
  for path in sorted((root / "images").rglob("*")):
    label = root / "labels" / path.relative_to(root / "images").with_suffix(".txt")
    if path.suffix.lower() not in (".jpg", ".jpeg", ".png") or not label.exists():
      continue
    image = cv2.imread(str(path))
    if image is None:
      continue
    h, w = image.shape[:2]
    rows = [[float(v) for v in line.split()[1:5]] for line in label.read_text().splitlines() if len(line.split()) == 5]
    boxes = np.array([[(x - bw / 2) * w, (y - bh / 2) * h, (x + bw / 2) * w, (y + bh / 2) * h] for x, y, bw, bh in rows])
    # Some source images are turned on their side or are close-ups. A bump ahead is always much wider than tall.
    if len(boxes) == 0 or np.any(boxes[:, 2] - boxes[:, 0] < 2.0 * (boxes[:, 3] - boxes[:, 1])):
      continue
    scale = min(1.0, MAX_SIDE / max(h, w))
    if scale < 1.0:
      image = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    digest = _dhash(image)
    video = re.match(r"VID-?\d+(-WA\d+)?", path.name)
    group = video.group(0) if video else path.name
    if not video:
      near = [i for i, other in enumerate(hashes) if np.count_nonzero(other != digest) <= 10]
      if near:
        group = samples[near[0]].group
    samples.append(Sample(path.name, group, subset_of(path.name), image, boxes * scale))
    hashes.append(digest)
  return samples


def split(samples: list[Sample], val_fraction: float = 0.2, seed: int = 0) -> tuple[list[Sample], list[Sample]]:
  """Split by scene, separately in each subset, so no scene is in both halves."""
  rng = np.random.default_rng(seed)
  val_groups: set[str] = set()
  for subset in sorted({s.subset for s in samples}):
    groups = sorted({s.group for s in samples if s.subset == subset})
    rng.shuffle(groups)
    val_groups.update(groups[:max(1, round(val_fraction * len(groups)))])
  return [s for s in samples if s.group not in val_groups], [s for s in samples if s.group in val_groups]


def crop_at(image: np.ndarray, boxes: np.ndarray, scale: float, center: tuple[float, float]) -> tuple[np.ndarray, np.ndarray]:
  """Scale the image, then cut SIZE x SIZE around ``center`` (source pixels). Boxes keep their visible part."""
  m = np.array([[scale, 0.0, SIZE / 2 - scale * center[0]], [0.0, scale, SIZE / 2 - scale * center[1]]])
  if scale < 0.6:  # warpAffine does not average, so shrink first
    image = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    m[:, :2] = np.eye(2)
  crop = cv2.warpAffine(image, m, (SIZE, SIZE), borderValue=(114, 114, 114))
  out = []
  for x1, y1, x2, y2 in boxes:
    full = np.array([x1, y1, x2, y2]) * scale + np.tile(SIZE / 2 - scale * np.array(center), 2)
    seen = np.clip(full, 0, SIZE)
    if (seen[2] - seen[0]) > 0.4 * (full[2] - full[0]) and (seen[3] - seen[1]) > 0.6 * (full[3] - full[1]):
      out.append(seen)
  return crop, np.array(out).reshape(-1, 4)


def darken(image: np.ndarray, rng: np.random.Generator) -> np.ndarray:
  """Low light: dim, noisy, slightly warm, with a headlight pool in the lower middle."""
  yy, xx = np.mgrid[0:SIZE, 0:SIZE].astype(np.float32) / SIZE
  pool = np.exp(-(((xx - rng.uniform(0.4, 0.6)) / 0.35) ** 2 + ((yy - rng.uniform(0.6, 0.9)) / 0.35) ** 2))
  gain = rng.uniform(0.12, 0.35) + rng.uniform(0.2, 0.6) * pool
  out = image.astype(np.float32) * gain[..., None] * np.array([0.85, 0.95, 1.1], dtype=np.float32)
  return np.clip(out + rng.normal(0.0, rng.uniform(2.0, 9.0), image.shape), 0, 255).astype(np.uint8)


def augment(sample: Sample, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
  box = sample.boxes[rng.integers(len(sample.boxes))]
  scale = float(np.exp(rng.uniform(*np.log(BUMP_WIDTH_PX)))) / (box[2] - box[0])
  cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
  center = (cx + rng.uniform(-90, 90) / scale, cy + rng.uniform(-150, 60) / scale)
  image, boxes = crop_at(sample.image, sample.boxes, scale, center)
  if rng.random() < 0.5:
    image, boxes = image[:, ::-1], boxes.copy()
    boxes[:, [0, 2]] = SIZE - boxes[:, [2, 0]]
  return photometric(image, rng), boxes


def photometric(image: np.ndarray, rng: np.random.Generator) -> np.ndarray:
  if rng.random() < 0.35:
    return darken(image, rng)
  out = image.astype(np.float32) * rng.uniform(0.6, 1.4) * rng.uniform(0.9, 1.1, 3).astype(np.float32)
  if rng.random() < 0.3:
    out = cv2.GaussianBlur(out, (3, 3), 0)
  return np.clip(out, 0, 255).astype(np.uint8)


def background_crop(image: np.ndarray, rng: np.random.Generator) -> np.ndarray:
  h, w = image.shape[:2]
  y, x = int(rng.integers(0, h - SIZE + 1)), int(rng.integers(0, w - SIZE + 1))
  return image[y:y + SIZE, x:x + SIZE]


def load_backgrounds(folder: Path | None) -> list[np.ndarray]:
  """Frames from drives that were checked by eye to have no bumps, at the road camera's own resolution."""
  images = [cv2.imread(str(p)) for p in sorted(folder.rglob("*.jpg"))] if folder else []
  return [i for i in images if i is not None and min(i.shape[:2]) >= SIZE]


def build_model(weights: Path, yolox_root: Path):
  import torch
  sys.path.insert(0, str(yolox_root))
  from yolox.exp import get_exp
  exp = get_exp(None, "yolox-nano")
  exp.num_classes = 1
  model = exp.get_model()
  state = torch.load(weights, map_location="cpu", weights_only=False)["model"]
  if state["head.cls_preds.0.weight"].shape[0] != 1:  # COCO weights: keep all but the 80-class outputs
    state = {k: v for k, v in state.items() if "cls_preds" not in k}
  model.load_state_dict(state, strict=False)
  return model


def train(model, samples: list[Sample], backgrounds: list[np.ndarray], epochs: int, batch: int, lr: float, seed: int) -> None:
  import torch
  device = "cuda" if torch.cuda.is_available() else "cpu"
  model.to(device).train()
  rng = np.random.default_rng(seed)
  # Night and unmarked bumps are rare in the data and the reason for this model, so show them more often.
  weights = np.array([{"marked": 1.0, "night": 2.0, "unmarked": 3.0}[s.subset] for s in samples])
  steps = max(1, len(samples) // batch)
  opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=5e-4)
  sched = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=epochs * steps, pct_start=0.1)
  for epoch in range(epochs):
    total = 0.0
    for _ in range(steps):
      images = np.zeros((batch, SIZE, SIZE, 3), np.uint8)
      targets = np.zeros((batch, 20, 5), np.float32)
      for i in range(batch):
        if backgrounds and rng.random() < 0.3:
          images[i] = photometric(background_crop(backgrounds[rng.integers(len(backgrounds))], rng), rng)
          continue
        images[i], boxes = augment(samples[rng.choice(len(samples), p=weights / weights.sum())], rng)
        for j, (x1, y1, x2, y2) in enumerate(boxes[:20]):
          targets[i, j] = (0, (x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1)
      x = torch.from_numpy(images).to(device).permute(0, 3, 1, 2).float()
      loss = model(x, torch.from_numpy(targets).to(device))["total_loss"]
      opt.zero_grad()
      loss.backward()
      torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
      opt.step()
      sched.step()
      total += float(loss.detach())
    print(f"epoch {epoch + 1}/{epochs} loss {total / steps:.3f}", flush=True)


def export(model, out: Path) -> None:
  import torch
  from yolox.models.network_blocks import SiLU
  from yolox.utils import replace_module
  model = replace_module(model.cpu().eval(), torch.nn.SiLU, SiLU)
  model.head.decode_in_inference = False

  class ChannelsFirst(torch.nn.Module):
    """tinygrad can't compile a graph that ends in YOLOX's transpose, so undo it. BumpNet turns the output back."""

    def __init__(self):
      super().__init__()
      self.model = model

    def forward(self, images):
      return self.model(images).permute(0, 2, 1)

  out.parent.mkdir(parents=True, exist_ok=True)
  torch.onnx.export(ChannelsFirst().eval(), torch.zeros(1, 3, SIZE, SIZE), str(out), input_names=["images"], output_names=["output"],
                    opset_version=11, dynamo=False)


def evaluate(onnx_path: Path, val: list[Sample], backgrounds: list[np.ndarray]) -> None:
  """Recall per light condition and distance, and how many bump-free crops get a detection."""
  from openpilot.selfdrive.heliora.speed_bump_vision import BumpNet
  net = BumpNet(onnx_path, score_thr=SCORE)
  if not net.available:
    raise SystemExit(net.fallback_reason)
  for subset in ("marked", "unmarked", "night"):
    rows = [s for s in val if s.subset == subset]
    line = []
    for label, width in EVAL_WIDTH_PX.items():
      hits = 0
      for s in rows:
        box = s.boxes[0]
        center = ((box[0] + box[2]) / 2, (box[1] + box[3]) / 2)
        crop, truth = crop_at(s.image, s.boxes[:1], width / (box[2] - box[0]), center)
        hits += any(_overlaps(d.box, truth[0]) for d in net.infer(crop))
      line.append(f"{label} {hits}/{len(rows)}")
    print(f"recall {subset:<9}" + "  ".join(line))
  rng = np.random.default_rng(1)
  crops = [background_crop(b, rng) for b in backgrounds]
  print(f"false detections on {len(crops)} bump-free crops: {sum(bool(net.infer(c)) for c in crops)}")


def _overlaps(a, b) -> bool:
  ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
  iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
  union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - ix * iy
  return ix * iy / max(union, 1e-6) > 0.3


def main() -> int:
  parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  parser.add_argument("--data", type=Path, required=True, help="folder with images/ and labels/ in YOLO format")
  parser.add_argument("--background", type=Path, help="bump-free road camera frames to train on")
  parser.add_argument("--val-background", type=Path, help="bump-free frames from other drives, for the false detection count")
  parser.add_argument("--weights", type=Path, help="yolox_nano.pth")
  parser.add_argument("--yolox-root", type=Path)
  parser.add_argument("--out", type=Path, required=True, help="where to write the .onnx")
  parser.add_argument("--evaluate-only", action="store_true", help="only measure the model at --out")
  parser.add_argument("--epochs", type=int, default=100)
  parser.add_argument("--batch", type=int, default=32)
  parser.add_argument("--lr", type=float, default=1e-3)
  parser.add_argument("--seed", type=int, default=0)
  args = parser.parse_args()

  samples = load_yolo_folder(args.data)
  train_set, val_set = split(samples, seed=args.seed)
  print(f"{len(train_set)} training and {len(val_set)} validation images")
  if args.evaluate_only:
    evaluate(args.out, val_set, load_backgrounds(args.val_background))
    return 0

  import torch
  torch.manual_seed(args.seed)
  model = build_model(args.weights, args.yolox_root)
  train(model, train_set, load_backgrounds(args.background), args.epochs, args.batch, args.lr, args.seed)
  torch.save({"model": model.state_dict()}, args.out.with_suffix(".pth"))
  export(model, args.out)
  evaluate(args.out, val_set, load_backgrounds(args.val_background))
  return 0


if __name__ == "__main__":
  raise SystemExit(main())
