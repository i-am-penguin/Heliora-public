#!/usr/bin/env python3
"""Offline teacher->student distillation pipeline for Heliora.

Large pretrained driving models (NVIDIA Alpamayo-R1-10B, Alpamayo 2 Super, comma Springbok 375M,
or OpenDriveLab UniAD / Senna) run OFFLINE on an RTX 3090 (or rented A100/H100) over public
driving segments to produce dense, safety-filtered pseudo-labels:
  - teacher_plan:       [N, 33, 15] float32 (resampled to openpilot ModelConstants.T_IDXS)
  - teacher_action:     [N, 2]      float32 (desired_lat_accel, desired_long_accel)
  - teacher_confidence: [N]         float32 in [0, 1]

These offline teacher labels are saved into a compact .npz pack and consumed by
training/train.py to distill into the comma four student (Scarab, 34M params) starting
from comma's shipped driving_supercombo.onnx weights.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
import time
from typing import Any

import numpy as np

from training.data.comma2k19 import IDX_N, PLAN_WIDTH, T_IDXS


@dataclass
class TeacherLabelPack:
  teacher_name: str
  teacher_plan: np.ndarray        # [N, 33, 15] float32
  teacher_action: np.ndarray      # [N, 2] float32
  teacher_confidence: np.ndarray  # [N] float32


def waypoints_to_openpilot_plan(
  waypoints_xyz: np.ndarray,
  waypoint_times: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
  """Resample arbitrary teacher 3D waypoints (e.g. Alpamayo 6.4s @ 10Hz) onto openpilot's 33-point T_IDXS."""
  pos = np.stack([
    np.interp(T_IDXS, waypoint_times, waypoints_xyz[:, c])
    for c in range(3)
  ], axis=-1).astype(np.float32)

  vel = np.gradient(pos, T_IDXS, axis=0, edge_order=1).astype(np.float32)
  acc = np.clip(np.gradient(vel, T_IDXS, axis=0, edge_order=1), -10.0, 10.0).astype(np.float32)

  # Estimate yaw from velocity vector in ego xy plane
  speed_xy = np.hypot(vel[:, 0], vel[:, 1])
  yaw = np.where(speed_xy > 0.5, np.arctan2(vel[:, 1], np.maximum(vel[:, 0], 1e-3)), 0.0).astype(np.float32)
  euler = np.stack([np.zeros_like(yaw), np.zeros_like(yaw), yaw], axis=-1)
  orate = np.clip(np.gradient(euler, T_IDXS, axis=0, edge_order=1), -2.0, 2.0).astype(np.float32)

  plan = np.concatenate([pos, vel, acc, euler, orate], axis=-1).astype(np.float32)
  lat_a = float(np.clip(np.interp(0.2, T_IDXS, vel[:, 0] * orate[:, 2]), -5.0, 5.0))
  lon_a = float(np.clip(np.interp(0.2, T_IDXS, acc[:, 0]), -6.0, 4.0))
  action = np.array([lat_a, lon_a], dtype=np.float32)
  return plan, action


def blend_teacher_and_ground_truth(
  gt_plan: np.ndarray,
  gt_action: np.ndarray,
  stock_plan_raw: np.ndarray,
  stock_action_raw: np.ndarray,
  alpha_teacher: float = 0.35,
) -> TeacherLabelPack:
  """Create a safety-filtered consensus teacher target pack from stock Scarab + ground truth.

  Used both as a fast baseline teacher when large VLA weights are not yet downloaded and as
  the safety floor in multi-teacher ensembles (down-weighting frames with large disagreement).
  """
  n = len(gt_plan)
  n_vals = IDX_N * PLAN_WIDTH
  stock_mu = stock_plan_raw[:, :n_vals].reshape(n, IDX_N, PLAN_WIDTH)
  stock_act = stock_action_raw[:, :2]

  # Blend trajectories and compute per-frame safety confidence from near-term agreement
  blended_plan = (1.0 - alpha_teacher) * gt_plan + alpha_teacher * stock_mu
  blended_action = (1.0 - alpha_teacher) * gt_action + alpha_teacher * stock_act

  near_mask = T_IDXS <= 3.0
  lat_disagree = np.mean(np.abs(stock_mu[:, near_mask, 1] - gt_plan[:, near_mask, 1]), axis=-1)
  # Smooth confidence decay when stock and human trajectory diverge strongly
  conf = np.exp(-lat_disagree / 2.0).astype(np.float32)
  conf = np.clip(conf, 0.1, 1.0)

  return TeacherLabelPack(
    teacher_name="scarab_gt_consensus",
    teacher_plan=blended_plan.astype(np.float32),
    teacher_action=blended_action.astype(np.float32),
    teacher_confidence=conf,
  )


def run_alpamayo_teacher_stub(
  model_id: str,
  feature_cache: Path,
  output_pack: Path,
) -> None:
  """Run NVIDIA Alpamayo-R1-10B (OpenMDW-1.1) or Alpamayo2-Super (NVIDIA Open Model License) offline.

  Requires CUDA GPU (RTX 3090 24GB w/ 4-bit bitsandbytes for Alpamayo-R1-10B, or A100/H100 for Alpamayo2-Super)
  plus transformers >= 4.49 and accelerate.
  """
  try:
    import torch
    import transformers  # noqa: F401
  except ImportError as e:
    raise RuntimeError(
      f"Alpamayo teacher requires PyTorch CUDA + transformers + bitsandbytes (pip install transformers accelerate bitsandbytes). Original error: {e}"
    )
  if not torch.cuda.is_available():
    raise RuntimeError(
      f"Cannot run {model_id} without a CUDA GPU. Run this step on the Windows RTX 3090 (WSL2) "
      f"or a rented cloud GPU, then pass --teacher-pack {output_pack} to training/train.py."
    )
  raise NotImplementedError(
    f"Download {model_id} from Hugging Face (huggingface-cli download {model_id}) and follow "
    f"training/README.md Section 5 to generate {output_pack} via waypoints_to_openpilot_plan()."
  )


def save_teacher_pack(pack: TeacherLabelPack, path: Path) -> Path:
  path.parent.mkdir(parents=True, exist_ok=True)
  np.savez_compressed(
    path,
    teacher_name=np.array(pack.teacher_name),
    teacher_plan=pack.teacher_plan,
    teacher_action=pack.teacher_action,
    teacher_confidence=pack.teacher_confidence,
  )
  return path


def main() -> None:
  ap = argparse.ArgumentParser(description="Generate offline teacher distillation label pack (.npz).")
  ap.add_argument("--teacher", choices=["scarab-consensus", "alpamayo-r1-10b", "alpamayo2-super"], default="scarab-consensus")
  ap.add_argument("--feature-cache", type=Path, required=True)
  ap.add_argument("--output", type=Path, required=True)
  ap.add_argument("--alpha", type=float, default=0.35)
  args = ap.parse_args()

  t0 = time.time()
  if args.teacher == "scarab-consensus":
    d = np.load(args.feature_cache, allow_pickle=False)
    pack = blend_teacher_and_ground_truth(
      gt_plan=d["target_plan"],
      gt_action=d["target_action"],
      stock_plan_raw=d["stock_plan_raw"],
      stock_action_raw=d["stock_action_raw"],
      alpha_teacher=args.alpha,
    )
    save_teacher_pack(pack, args.output)
    print(f"[teachers] Saved {pack.teacher_name} pack ({len(pack.teacher_confidence)} frames, "
          f"mean_conf={pack.teacher_confidence.mean():.3f}) in {time.time() - t0:.2f}s -> {args.output}")
  elif args.teacher == "alpamayo-r1-10b":
    run_alpamayo_teacher_stub("nvidia/Alpamayo-R1-10B", args.feature_cache, args.output)
  else:
    run_alpamayo_teacher_stub("nvidia/Alpamayo2-Super", args.feature_cache, args.output)


if __name__ == "__main__":
  main()
