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
  find_comma2k19_segments,
  iter_comma2k19_segment,
  iter_synthetic_samples,
)
from training.metrics import trajectory_metrics
from training.models.scarab_policy import get_output_slices
from training.train import split_train_val_indices


def _session(onnx_path: Path, use_cuda: bool) -> tuple[ort.InferenceSession, dict[str, slice]]:
  slices = get_output_slices(onnx_path)
  avail = ort.get_available_providers()
  providers = ["CUDAExecutionProvider", "CPUExecutionProvider"] if (use_cuda and "CUDAExecutionProvider" in avail) else ["CPUExecutionProvider"]
  opts = ort.SessionOptions()
  opts.log_severity_level = 3
  sess = ort.InferenceSession(str(onnx_path), sess_options=opts, providers=providers)
  return sess, slices


def _empty_state() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
  return (
    np.zeros((2, 5, 6, 128, 256), dtype=np.uint8),
    np.zeros((132, 1, 8), dtype=np.float32),
    np.zeros((128, 1, 512), dtype=np.float32),
  )


def _run_onnx_eval_stream(
  onnx_path: Path,
  sample_iter_factory,
  use_cuda: bool = False,
) -> dict[str, float]:
  sess, slices = _session(onnx_path, use_cuda)
  state_img_q, state_desire_q, state_feat_q = _empty_state()

  pred_plans, tgt_plans = [], []
  act_lat_list, act_lon_list, lat_ms = [], [], []
  n_scored = 0
  prev_seg = None

  for s in sample_iter_factory():
    if s.segment_id != prev_seg:
      state_img_q, state_desire_q, state_feat_q = _empty_state()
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
    dt_ms = (time.perf_counter() - t0) * 1000.0

    if not s.emit:
      continue

    raw = outs[0]
    if not np.all(np.isfinite(raw)):
      raise RuntimeError(f"Non-finite output from {onnx_path} on frame {s.frame_idx}")

    pred_plans.append(raw[slices["plan"]].astype(np.float32))
    tgt_plans.append(s.target_plan.astype(np.float32))
    act_raw = raw[slices["action"]]
    act_lat_list.append(float(abs(act_raw[0] - s.target_action[0])))
    act_lon_list.append(float(abs(act_raw[1] - s.target_action[1])))
    lat_ms.append(dt_ms)
    n_scored += 1

  if n_scored == 0:
    raise RuntimeError(f"No held-out frames scored for {onnx_path}")

  metrics = trajectory_metrics(np.stack(pred_plans), np.stack(tgt_plans))
  metrics.update({
    "num_frames": n_scored,
    "action_lat_mae": float(np.mean(act_lat_list)),
    "action_long_mae": float(np.mean(act_lon_list)),
    "inference_median_ms": float(np.median(lat_ms)),
  })
  return metrics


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
  max_val_segments: int = 0,
) -> dict[str, Any]:
  if synthetic or comma2k19_dir is None:
    samples = list(iter_synthetic_samples(num_frames=max_frames))
    seg_ids = np.array([s.segment_id for s in samples])
    _, val_idx = split_train_val_indices(seg_ids, val_fraction)
    val_set = set(int(i) for i in val_idx)

    def factory():
      for i, s in enumerate(samples):
        if i in val_set:
          yield s
  else:
    segs = find_comma2k19_segments(comma2k19_dir)
    for extra in extra_dirs or []:
      if Path(extra).exists():
        segs += find_comma2k19_segments(Path(extra))
    if max_segments and max_segments > 0:
      segs = segs[:max_segments]
    if not segs:
      raise FileNotFoundError(f"No comma2k19 segments in {comma2k19_dir}")
    dummy_ids = np.array(["/".join(p.parts[-3:]) for p in segs])
    _, val_seg_idx = split_train_val_indices(dummy_ids, val_fraction)
    val_segs = [segs[int(i)] for i in val_seg_idx]
    if max_val_segments and max_val_segments > 0:
      val_segs = val_segs[:max_val_segments]

    def factory():
      for seg in val_segs:
        yield from iter_comma2k19_segment(seg, max_frames=max_frames, frame_stride=frame_stride)

  stock_metrics = _run_onnx_eval_stream(stock_onnx, factory, use_cuda=use_cuda)
  cand_metrics = _run_onnx_eval_stream(candidate_onnx, factory, use_cuda=use_cuda)

  deltas = {}
  for k in (
    "plan_ade_m", "plan_fde_m", "plan_lat_mae_m", "plan_lat_near_mae_m", "plan_long_mae_m",
    "max_lat_err_p99_m", "action_lat_mae", "action_long_mae",
  ):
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
  ap.add_argument("--max-val-segments", type=int, default=0,
                  help="Cap held-out segments scored after the train/val split (0 = all val segments).")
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
    max_val_segments=args.max_val_segments,
  )
  args.output_json.parent.mkdir(parents=True, exist_ok=True)
  args.output_json.write_text(json.dumps(report, indent=2))
  print(json.dumps(report, indent=2))


if __name__ == "__main__":
  main()
