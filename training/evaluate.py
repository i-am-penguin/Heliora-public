#!/usr/bin/env python3
"""Evaluate a candidate fine-tuned ONNX model against stock driving_supercombo.onnx on held-out segments."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import time
from typing import Any

import numpy as np
import onnxruntime as ort

from training.data.comma2k19 import (
  IDX_N,
  PLAN_WIDTH,
  T_IDXS,
  find_comma2k19_segments,
  iter_comma2k19_segment,
  iter_synthetic_samples,
)
from training.models.scarab_policy import get_output_slices
from training.train import split_train_val_indices


def _run_onnx_eval(
  onnx_path: Path,
  samples: list[Any],
  use_cuda: bool = False,
) -> dict[str, float]:
  slices = get_output_slices(onnx_path)
  avail = ort.get_available_providers()
  providers = ["CUDAExecutionProvider", "CPUExecutionProvider"] if (use_cuda and "CUDAExecutionProvider" in avail) else ["CPUExecutionProvider"]
  opts = ort.SessionOptions()
  opts.log_severity_level = 3
  sess = ort.InferenceSession(str(onnx_path), sess_options=opts, providers=providers)

  state_img_q = np.zeros((2, 5, 6, 128, 256), dtype=np.uint8)
  state_desire_q = np.zeros((132, 1, 8), dtype=np.float32)
  state_feat_q = np.zeros((128, 1, 512), dtype=np.float32)

  near_mask = T_IDXS <= 3.0
  ade_list, lat_mae_list, lat_near_list, lon_mae_list = [], [], [], []
  lat_max_list, act_lat_list, act_lon_list, lat_ms = [], [], [], []

  prev_seg = None
  for s in samples:
    if s.segment_id != prev_seg:
      state_img_q.fill(0)
      state_desire_q.fill(0)
      state_feat_q.fill(0)
      prev_seg = s.segment_id

    t0 = time.perf_counter()
    outs, state_img_q, state_desire_q, state_feat_q = sess.run(None, {
      "new_img": s.new_img,
      "desire": s.desire,
      "traffic_convention": s.traffic_convention,
      "action_t": s.action_t,
      "state_img_q": state_img_q,
      "state_desire_q": state_desire_q,
      "state_feat_q": state_feat_q,
    })
    lat_ms.append((time.perf_counter() - t0) * 1000.0)

    raw = outs[0]
    if not np.all(np.isfinite(raw)):
      raise RuntimeError(f"Non-finite output from {onnx_path} on frame {s.frame_idx}")

    plan_raw = raw[slices["plan"]]
    plan_mu = plan_raw[: IDX_N * PLAN_WIDTH].reshape(IDX_N, PLAN_WIDTH)
    act_raw = raw[slices["action"]]

    pos_diff = plan_mu[:, 0:3] - s.target_plan[:, 0:3]
    ade_list.append(float(np.mean(np.linalg.norm(pos_diff[:, 0:2], axis=-1))))
    lat_abs = np.abs(pos_diff[:, 1])
    lat_mae_list.append(float(np.mean(lat_abs)))
    lat_near_list.append(float(np.mean(lat_abs[near_mask])))
    lat_max_list.append(float(np.max(lat_abs[near_mask])))
    lon_mae_list.append(float(np.mean(np.abs(pos_diff[:, 0]))))
    act_lat_list.append(float(abs(act_raw[0] - s.target_action[0])))
    act_lon_list.append(float(abs(act_raw[1] - s.target_action[1])))

  return {
    "num_frames": len(samples),
    "plan_ade_m": float(np.mean(ade_list)),
    "plan_lat_mae_m": float(np.mean(lat_mae_list)),
    "plan_lat_near_mae_m": float(np.mean(lat_near_list)),
    "plan_long_mae_m": float(np.mean(lon_mae_list)),
    "max_lat_err_p99_m": float(np.percentile(lat_max_list, 99)),
    "action_lat_mae": float(np.mean(act_lat_list)),
    "action_long_mae": float(np.mean(act_lon_list)),
    "inference_median_ms": float(np.median(lat_ms)),
  }


def evaluate_models(
  stock_onnx: Path,
  candidate_onnx: Path,
  comma2k19_dir: Path | None,
  max_frames: int = 120,
  frame_stride: int = 4,
  val_fraction: float = 0.2,
  synthetic: bool = False,
  use_cuda: bool = False,
  extra_dirs: list[Path] | None = None,
  max_segments: int = 0,
) -> dict[str, Any]:
  if synthetic or comma2k19_dir is None:
    all_samples = list(iter_synthetic_samples(num_frames=max_frames))
  else:
    segs = find_comma2k19_segments(comma2k19_dir)
    for extra in extra_dirs or []:
      if Path(extra).exists():
        segs += find_comma2k19_segments(Path(extra))
    if max_segments and max_segments > 0:
      segs = segs[:max_segments]
    if not segs:
      raise FileNotFoundError(f"No comma2k19 segments in {comma2k19_dir}")
    all_samples = []
    for seg in segs:
      all_samples.extend(iter_comma2k19_segment(seg, max_frames=max_frames, frame_stride=frame_stride))

  seg_ids = np.array([s.segment_id for s in all_samples])
  _, val_idx = split_train_val_indices(seg_ids, val_fraction)
  val_samples = [all_samples[int(i)] for i in val_idx]

  stock_metrics = _run_onnx_eval(stock_onnx, val_samples, use_cuda=use_cuda)
  cand_metrics = _run_onnx_eval(candidate_onnx, val_samples, use_cuda=use_cuda)

  deltas = {}
  for k in ("plan_ade_m", "plan_lat_mae_m", "plan_lat_near_mae_m", "plan_long_mae_m", "max_lat_err_p99_m", "action_lat_mae", "action_long_mae"):
    deltas[k] = cand_metrics[k] - stock_metrics[k]

  return {
    "stock_onnx": str(stock_onnx),
    "candidate_onnx": str(candidate_onnx),
    "stock": stock_metrics,
    "candidate": cand_metrics,
    "delta_candidate_minus_stock": deltas,
  }


def main() -> None:
  ap = argparse.ArgumentParser(description="Evaluate candidate ONNX vs stock driving_supercombo.onnx.")
  ap.add_argument("--stock-onnx", type=Path, default=Path("openpilot/selfdrive/modeld/models/driving_supercombo.onnx"))
  ap.add_argument("--candidate-onnx", type=Path, required=True)
  ap.add_argument("--comma2k19-dir", type=Path, default=Path("/workspace/heliora-data/comma2k19_sample"))
  ap.add_argument("--max-frames", type=int, default=120)
  ap.add_argument("--frame-stride", type=int, default=4)
  ap.add_argument("--val-fraction", type=float, default=0.2)
  ap.add_argument("--synthetic", action="store_true")
  ap.add_argument("--cuda", action="store_true")
  ap.add_argument("--output-json", type=Path, required=True)
  ap.add_argument("--extra-data-dir", action="append", default=None)
  ap.add_argument("--max-segments", type=int, default=0)
  args = ap.parse_args()

  report = evaluate_models(
    stock_onnx=args.stock_onnx,
    candidate_onnx=args.candidate_onnx,
    comma2k19_dir=None if args.synthetic else args.comma2k19_dir,
    max_frames=args.max_frames,
    frame_stride=args.frame_stride,
    val_fraction=args.val_fraction,
    synthetic=args.synthetic,
    use_cuda=args.cuda,
    extra_dirs=args.extra_data_dir,
    max_segments=args.max_segments,
  )
  args.output_json.parent.mkdir(parents=True, exist_ok=True)
  args.output_json.write_text(json.dumps(report, indent=2))
  print(json.dumps(report, indent=2))


if __name__ == "__main__":
  main()
