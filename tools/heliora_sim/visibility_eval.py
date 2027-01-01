#!/usr/bin/env python3
"""
What heliora/visibility.py says about road videos, as they are and with fog, glare or a smeared lens added.

On clear videos every look as it is has to stay above POOR. Used on 24 public minutes of comma2k19 (huggingface.co/datasets/commaai/comma2k19,
compression_challenge/test_videos.zip, focal length 910), day and night.

  python tools/heliora_sim/visibility_eval.py --focal 910 video.hevc ...
"""
from __future__ import annotations

import argparse
import math
from collections.abc import Callable, Iterator
from multiprocessing import Pool

import numpy as np

from openpilot.selfdrive.heliora.visibility import LOOK_HZ, MIN_SPEED, POOR, VERY_POOR, View, VisibilityTracker, horizon_contrast

CAMERA_HEIGHT = 1.22  # m
BACKDROP_M = 150.0  # how far away the trees and houses above the horizon are taken to be


def add_fog(y: np.ndarray, horizon: float, focal: float, visible_m: float) -> np.ndarray:
  """Koschmieder's law on a flat road: at visible_m, 5% of the contrast is left"""
  below = np.arange(y.shape[0]) - horizon
  distance = np.minimum(CAMERA_HEIGHT * focal / np.maximum(below, 1.0), BACKDROP_M)
  left = np.exp(-3.0 * distance / visible_m)[:, None]
  return y * left + max(60.0, 0.9 * float(np.percentile(y, 95))) * (1.0 - left)


def add_glare(y: np.ndarray, horizon: float, strength: float) -> np.ndarray:
  """A low sun, and the light it scatters on the windscreen"""
  rows, cols = np.mgrid[0:y.shape[0], 0:y.shape[1]]
  away = np.hypot(cols - 0.55 * y.shape[1], rows - horizon + 0.15 * y.shape[0]) / y.shape[1]
  return np.minimum(255.0, y + strength * np.exp(-away / 0.25))


def smear(y: np.ndarray, pixels: float) -> np.ndarray:
  import cv2
  return cv2.GaussianBlur(y, (0, 0), pixels * y.shape[1] / 1164)


def cases(horizon: float, focal: float) -> dict[str, Callable[[np.ndarray], np.ndarray]]:
  return {"as it is": lambda y: y} | \
    {f"fog, {m} m": lambda y, m=m: add_fog(y, horizon, focal, m) for m in (1000, 500, 300, 200, 100, 60)} | \
    {f"glare {s}": lambda y, s=s: add_glare(y, horizon, s) for s in (100, 250, 600)} | \
    {f"smeared lens {s}": lambda y, s=s: smear(y, s) for s in (4, 10, 25)}


def frames(path: str) -> Iterator[np.ndarray]:
  import cv2
  video, step, i = cv2.VideoCapture(path), round(20 / LOOK_HZ), 0
  while video.grab():
    if i % step == 0:
      yield cv2.cvtColor(video.retrieve()[1], cv2.COLOR_BGR2GRAY)
    i += 1


def measure(job: tuple[str, float]) -> dict[str, list[float]]:
  path, focal = job
  out: dict[str, list[float]] = {}
  for y in frames(path):
    middle = (y.shape[1] / 2, y.shape[0] / 2)
    for name, change in cases(middle[1], focal).items():
      contrast = horizon_contrast(change(y.astype(np.float32)), middle, focal)
      assert contrast is not None
      out.setdefault(name, []).append(contrast)
  return out


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  parser.add_argument("videos", nargs="+")
  parser.add_argument("--focal", type=float, default=910.0)
  args = parser.parse_args()
  with Pool() as pool:
    videos = pool.map(measure, [(v, args.focal) for v in args.videos], chunksize=1)
  print(f"{'':18} {'lowest':>7} {'median':>7} {'< poor':>7} {'< very poor':>12}   videos called poor, very poor")
  for name in videos[0]:
    looks = np.concatenate([v[name] for v in videos])
    worst = []
    for v in videos:
      tracker = VisibilityTracker()
      worst.append(max(tracker.update(c, 2 * MIN_SPEED, math.inf, i / LOOK_HZ) for i, c in enumerate(v[name])))
    print(f"{name:18} {looks.min():7.3f} {np.median(looks):7.3f} {(looks < POOR).mean():7.0%} {(looks < VERY_POOR).mean():12.0%}   "
          + f"{sum(w == View.poor for w in worst)}, {sum(w == View.very_poor for w in worst)} of {len(videos)}")


if __name__ == "__main__":
  main()
