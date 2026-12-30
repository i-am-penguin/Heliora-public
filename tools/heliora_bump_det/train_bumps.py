#!/usr/bin/env python3
"""Fine-tune YOLOX-Nano (Apache-2.0) to find speed bumps. See README.md for the data, licences and release checks.

Every training sample is a 416x416 crop at the scale the car sees, because bumpd feeds the
model a native-resolution crop of the road camera instead of a shrunken full frame.
"""
from __future__ import annotations

import argparse
import re
import sys
from dataclasses import dataclass, replace
from pathlib import Path

import cv2
import numpy as np

SIZE = 416
# A 3.5 m wide lane is about 400 px wide at 10 m and 80 px at 50 m on the comma four road camera.
BUMP_WIDTH_PX = (80, 420)
EVAL_WIDTH_PX = {40: 100, 28: 140, 20: 200}  # of a 3.5 m wide bump at each distance
REFERENCE_FOCAL_PX = 1141.5  # comma four road camera, as in speed_bump_vision.py
ROWS_ABOVE_HORIZON = 100
CAMERA_HEIGHT_M = 1.22
WIDE_ROWS_ABOVE_HORIZON = 180  # of the frames that drive_frames.py writes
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
  """The Hugging Face set mixes three sources, recognizable by file name."""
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


def crop_at(image: np.ndarray, boxes: np.ndarray, scale: float, center: tuple[float, float], fill: int = 114) -> tuple[np.ndarray, np.ndarray]:
  """Scale the image, then cut SIZE x SIZE around ``center`` (source pixels). Boxes keep their visible part."""
  m = np.array([[scale, 0.0, SIZE / 2 - scale * center[0]], [0.0, scale, SIZE / 2 - scale * center[1]]])
  if scale < 0.6:  # warpAffine does not average, so shrink first
    image = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    m[:, :2] = np.eye(2)
  crop = cv2.warpAffine(image, m, (SIZE, SIZE), borderValue=(fill, fill, fill))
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


def on_road(sample: Sample, background: np.ndarray, rng: np.random.Generator, distance: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
  """Blend the bump into a road camera frame, at the height a bump of that size has in the car's view.

  Otherwise every bump comes from a phone photo and every bump-free crop from a road camera, and
  the model can learn to tell the cameras apart instead of the roads.
  """
  box = sample.boxes[rng.integers(len(sample.boxes))]
  bump_m = rng.uniform(3.5, 7.0)
  # A tall box is a photo from close by, which would look wrong far away.
  farthest = float(np.clip(12.0 * (box[2] - box[0]) / (bump_m * (box[3] - box[1])), 12.0, 45.0))
  distance = distance or float(np.exp(rng.uniform(*np.log((10.0, farthest)))))
  scale = min(REFERENCE_FOCAL_PX * bump_m / distance, BUMP_WIDTH_PX[1]) / (box[2] - box[0])
  road = background_crop(background, rng)
  x2 = SIZE / 2 + rng.uniform(-70, 70) + scale * (box[2] - box[0]) / 2
  y2 = ROWS_ABOVE_HORIZON + REFERENCE_FOCAL_PX * CAMERA_HEIGHT_M / distance + rng.uniform(-15, 15)
  center = (box[2] - (x2 - SIZE / 2) / scale, box[3] - (y2 - SIZE / 2) / scale)
  image, boxes = crop_at(sample.image, box[None], scale, center)
  if len(boxes) == 0:
    return augment(sample, rng)

  # Keep the bump and a rim of its own road, and fade out from there. The photo may end before the rim does.
  x1, y1, x2, y2 = boxes[0]
  rim = 0.15 * (y2 - y1) + 3
  h, w = sample.image.shape[:2]
  inside, _ = crop_at(np.full((h, w), 255, np.uint8), np.empty((0, 4)), scale, center, fill=0)
  mask = np.zeros((SIZE, SIZE), np.uint8)
  mask[max(0, int(y1 - rim)):int(y2 + rim), max(0, int(x1 - rim)):int(x2 + rim)] = 255
  mask = cv2.erode(np.minimum(mask, inside), np.ones((3, 3), np.uint8), borderValue=255)
  soft = cv2.GaussianBlur(mask, (0, 0), max(1.0, rim / 3)).astype(np.float32)[..., None] / 255
  soft *= (inside > 0)[..., None]
  area = mask > 0
  if not area.any():
    return augment(sample, rng)
  gain = np.clip((road[area].mean(axis=0) + 8.0) / (image[area].mean(axis=0) + 8.0), 0.1, 2.5)
  gain **= rng.uniform(0.6, 1.0)
  return np.clip(image * gain * soft + road * (1.0 - soft), 0, 255).astype(np.uint8), boxes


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
  """The car's view of a drive_frames.py frame, moved about a bit for calibration and road slope."""
  h, w = image.shape[:2]
  y = int(np.clip(WIDE_ROWS_ABOVE_HORIZON - ROWS_ABOVE_HORIZON + rng.integers(-25, 26), 0, h - SIZE))
  x = int(np.clip((w - SIZE) // 2 + rng.integers(-150, 151), 0, w - SIZE))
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


def make_sample(samples: list[Sample], chance: np.ndarray, backgrounds: list[np.ndarray], hard: list[np.ndarray],
                rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
  """One training crop and its bumps: 40% without a bump, 35% blended into a road camera frame, 25% as photographed."""
  kind = rng.random() if backgrounds else 1.0
  if kind < 0.4:
    if hard and kind < 0.2:
      image = hard[rng.integers(len(hard))]
    else:
      image = background_crop(backgrounds[rng.integers(len(backgrounds))], rng)
    return photometric(image[:, ::-1] if rng.random() < 0.5 else image, rng), np.empty((0, 4))
  sample = samples[rng.choice(len(samples), p=chance)]
  if sample.subset == "drive" and kind < 0.7:  # already the car's view, so only move it a little
    center = (SIZE / 2 + rng.uniform(-60, 60), SIZE / 2 + rng.uniform(-25, 25))
    image, boxes = crop_at(sample.image, sample.boxes, rng.uniform(0.85, 1.2), center)
    return photometric(image, rng), boxes
  if kind < 0.75 or (backgrounds and sample.subset == "close"):
    image, boxes = on_road(sample, backgrounds[rng.integers(len(backgrounds))], rng)
    return photometric(image, rng), boxes
  return augment(sample, rng)


def train(model, samples: list[Sample], backgrounds: list[np.ndarray], hard: list[np.ndarray], epochs: int, batch: int, lr: float,
          seed: int, checkpoint: Path):
  import torch
  from yolox.utils import ModelEMA
  device = "cuda" if torch.cuda.is_available() else "cpu"
  model.to(device).train()
  rng = np.random.default_rng(seed)
  # Night and unmarked bumps are rare in the data and the reason for this model, so show them more often.
  weights = np.array([{"marked": 1.0, "close": 1.0, "drive": 2.0, "night": 2.0, "unmarked": 4.0}[s.subset] for s in samples])
  chance = weights / weights.sum()
  average = ModelEMA(model, 0.998)
  steps = max(1, len(samples) // batch)
  opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=5e-4)
  sched = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=epochs * steps, pct_start=0.1)
  for epoch in range(epochs):
    total = 0.0
    for _ in range(steps):
      images = np.zeros((batch, SIZE, SIZE, 3), np.uint8)
      targets = np.zeros((batch, 20, 5), np.float32)
      for i in range(batch):
        images[i], boxes = make_sample(samples, chance, backgrounds, hard, rng)
        for j, (x1, y1, x2, y2) in enumerate(boxes[:20]):
          targets[i, j] = (0, (x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1)
      x = torch.from_numpy(images).to(device).permute(0, 3, 1, 2).float()
      loss = model(x, torch.from_numpy(targets).to(device))["total_loss"]
      opt.zero_grad()
      loss.backward()
      torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
      opt.step()
      sched.step()
      average.update(model)
      total += float(loss.detach())
    print(f"epoch {epoch + 1}/{epochs} loss {total / steps:.3f}", flush=True)
    torch.save({"model": average.ema.state_dict()}, checkpoint)
  return average.ema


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
    for meters, width in EVAL_WIDTH_PX.items():
      hits = 0
      for s in rows:
        box = s.boxes[0]
        center = ((box[0] + box[2]) / 2, (box[1] + box[3]) / 2)
        crop, truth = crop_at(s.image, s.boxes[:1], width / (box[2] - box[0]), center)
        hits += any(_overlaps(d.box, truth[0]) for d in net.infer(crop))
      line.append(f"{meters} m {hits}/{len(rows)}")
    print(f"recall {subset:<9}as photographed  " + "  ".join(line))
    if not backgrounds:
      continue
    line = []
    for meters in EVAL_WIDTH_PX:
      rng, hits = np.random.default_rng(meters), 0
      for s in rows:
        crop, truth = on_road(s, backgrounds[rng.integers(len(backgrounds))], rng, float(meters))
        hits += any(_overlaps(d.box, truth[0]) for d in net.infer(crop))
      line.append(f"{meters} m {hits}/{len(rows)}")
    print(f"recall {subset:<9}on a drive       " + "  ".join(line))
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
  parser.add_argument("--close-ups", type=Path, help="more photos in the same layout, cut close around the bump, for training only")
  parser.add_argument("--drives", type=Path, help="crops of real bumps from drives in the same layout, as the model sees them, for training only")
  parser.add_argument("--background", type=Path, help="bump-free road camera frames to train on, from drive_frames.py")
  parser.add_argument("--hard", type=Path, help="bump-free crops that an earlier model mistook for a bump, from drive_frames.py")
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
  if args.close_ups:
    train_set += [replace(s, subset="close") for s in load_yolo_folder(args.close_ups)]
  if args.drives:
    train_set += [replace(s, subset="drive") for s in load_yolo_folder(args.drives)]
  model = train(model, train_set, load_backgrounds(args.background), load_backgrounds(args.hard), args.epochs, args.batch, args.lr, args.seed,
                args.out.with_suffix(".pth"))
  export(model, args.out)
  evaluate(args.out, val_set, load_backgrounds(args.val_background))
  return 0


if __name__ == "__main__":
  raise SystemExit(main())
