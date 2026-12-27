"""commaVQ dataset loader (MIT License: https://github.com/commaai/commavq).

commaVQ provides 100,000 minutes of driving video compressed into 128 VQ-VAE tokens/frame
(20 Hz, 1200 frames per 1-minute segment) plus pose/speed metadata when paired with
comma's Hugging Face dataset (https://huggingface.co/datasets/commaai/commavq).

Use cases in Heliora:
- Temporal world-model / latent-dynamics pretraining over 128-token driving sequences.
- Optional auxiliary supervision when decoded via comma's public VQ-VAE decoder.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import numpy as np


@dataclass
class CommaVQSegment:
  segment_id: str
  tokens: np.ndarray        # [T, 128] int16/uint16 VQ-VAE codebook indices (0..1023)
  poses: np.ndarray | None  # optional [T, 6] or [T, 7] pose array if present


def find_commavq_files(root: Path) -> list[Path]:
  """Find all .npy token files in a local commaVQ checkout."""
  root = Path(root)
  return sorted(root.rglob("*.npy"))


def iter_commavq_segments(root: Path, max_segments: int | None = None) -> Iterator[CommaVQSegment]:
  files = find_commavq_files(root)
  if max_segments is not None:
    files = files[:max_segments]
  for path in files:
    arr = np.load(path)
    if arr.ndim == 2 and arr.shape[1] == 128:
      tokens = arr
    elif arr.ndim == 3 and arr.shape[1] * arr.shape[2] == 128:
      tokens = arr.reshape(arr.shape[0], 128)
    else:
      continue
    pose_path = path.with_suffix(".poses.npy")
    poses = np.load(pose_path) if pose_path.exists() else None
    yield CommaVQSegment(segment_id=path.stem, tokens=tokens, poses=poses)
