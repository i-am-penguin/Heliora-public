#!/usr/bin/env python3
"""Cut training images without bumps out of recorded drives, for train_bumps.py.

  python tools/heliora_bump_det/drive_frames.py --out frames --model earlier.onnx --segments 11.hevc:11.zst 12.hevc:12.zst

Writes one frame every two seconds to frames/background, somewhat larger than the car's view so that
training can move it about. With --model it also writes what that model takes for a bump to frames/hard.
Look through both folders and delete every image with a real bump before training.
"""
from __future__ import annotations

import argparse
import os
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from PIL import Image

from openpilot.selfdrive.heliora.bumpd import FRAMES_PER_RUN
from openpilot.selfdrive.heliora.speed_bump_vision import BumpNet, crop_road
from openpilot.selfdrive.heliora.speed_bumps import MAX_ROAD_SPEED
from tools.heliora_bump_det.check_drive import camera_of, frames, horizon_of, read_log

WIDE_SIZE = (1100, 560)
WIDE_ROWS_ABOVE_HORIZON = 180
BACKGROUND_EVERY = 20  # runs of 0.1 s
HARD_EVERY = 5
HARD_SCORE = 0.2


def save(bgr: np.ndarray, path: Path) -> None:
  Image.fromarray(bgr[..., ::-1]).save(path, quality=93)


def cut(job: tuple[str, Path, str | None]) -> tuple[int, int]:
  segment, out, model = job
  net = BumpNet(model, score_thr=HARD_SCORE) if model else None
  if net is not None and not net.available:
    raise SystemExit(net.fallback_reason)
  video, log_path = segment.split(":")
  camera, log = camera_of(video), read_log(log_path)
  horizon = horizon_of(log, camera)
  written = [0, 0]
  if not log.speed:
    return 0, 0
  speed_t, speed = np.array(log.speed).T
  next_hard = 0
  for i, buf in enumerate(frames(video, camera)):
    index = i * FRAMES_PER_RUN
    if index >= len(log.frame_t):
      break
    if not 0.5 <= np.interp(log.frame_t[index], speed_t, speed) <= MAX_ROAD_SPEED:
      continue
    name = f"{Path(video).stem}_{index:04d}.jpg"
    if i % BACKGROUND_EVERY == 0:
      save(crop_road(buf, horizon, camera.focal_length, WIDE_SIZE, WIDE_ROWS_ABOVE_HORIZON)[0], out / "background" / name)
      written[0] += 1
    if net is not None and i >= next_hard:
      crop = crop_road(buf, horizon, camera.focal_length)[0]
      if net.infer(crop):
        save(crop, out / "hard" / name)
        written[1] += 1
        next_hard = i + HARD_EVERY
  return written[0], written[1]


def main() -> int:
  parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  parser.add_argument("--segments", nargs="+", required=True, metavar="VIDEO:LOG")
  parser.add_argument("--out", type=Path, required=True)
  parser.add_argument("--model", help="an earlier model, to collect its mistakes")
  parser.add_argument("--workers", type=int, default=os.cpu_count() or 1)
  args = parser.parse_args()
  for folder in ("background", "hard"):
    (args.out / folder).mkdir(parents=True, exist_ok=True)
  with Pool(args.workers) as pool:
    counts = pool.map(cut, [(s, args.out, args.model) for s in args.segments], chunksize=1)
  print(f"{sum(c[0] for c in counts)} background frames and {sum(c[1] for c in counts)} mistakes")
  return 0


if __name__ == "__main__":
  raise SystemExit(main())
