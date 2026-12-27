#!/usr/bin/env python3
"""Offline NVIDIA Alpamayo-R1-10B teacher labeling for Heliora (4-bit on RTX 3090).

Alpamayo-R1-10B (https://huggingface.co/nvidia/Alpamayo-R1-10B, weights OpenMDW-1.1,
code Apache-2.0 https://github.com/NVlabs/alpamayo) predicts a 6.4 s future trajectory
(64 waypoints at 10 Hz) from camera frames + 1.6 s of ego-motion history.

This script labels comma2k19 frames in EXACTLY the same order as
training.train.extract_or_load_features, so the resulting teacher pack lines up
row-by-row with the feature cache. Keyframes are labeled every --keyframe-stride
extracted frames and linearly interpolated in between.

Any failure (no CUDA, download failure, missing alpamayo_r1 package, OOM) exits
with code 3 so the caller can fall back to the consensus teacher.

Usage:
  python -m training.distill.alpamayo_teacher --feature-cache CACHE.npz \
      --comma2k19-dir DATA --max-frames 1200 --frame-stride 2 --output teacher_pack.npz
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from training.data.comma2k19 import (
  T_IDXS,
  _quat_wxyz_to_rot,
  compute_ego_targets_from_poses,
  find_comma2k19_segments,
)
from training.distill.teachers import TeacherLabelPack, save_teacher_pack, waypoints_to_openpilot_plan

EXIT_UNAVAILABLE = 3
HIST_STEPS = 16
HIST_DT = 0.1
ALPAMAYO_DT = 0.1


class TeacherUnavailable(RuntimeError):
  pass


def extraction_order(comma2k19_dir: Path, max_frames: int, frame_stride: int,
                     extra_dirs: list[Path] | None = None) -> list[tuple[Path, int]]:
  """Reproduce the (segment, frame_idx) order used by feature extraction."""
  order: list[tuple[Path, int]] = []
  roots = [comma2k19_dir] + list(extra_dirs or [])
  tc_at = (0.2, 0.2)
  for root in roots:
    for seg in find_comma2k19_segments(root):
      gp = seg / "global_pose"
      times = np.load(gp / "frame_times")
      n_total = min(len(times), len(np.load(gp / "frame_positions")))
      n_decode = min(n_total, max_frames) if max_frames else n_total
      n_video = count_video_frames(seg / "video.hevc")
      n_usable = min(n_decode, n_video, n_total)
      poses = [np.load(gp / k) for k in ("frame_positions", "frame_orientations", "frame_velocities")]
      for idx in range(0, n_usable, max(1, frame_stride)):
        if compute_ego_targets_from_poses(*poses, times, idx, tc_at) is None:
          break
        order.append((seg, idx))
  return order


def count_video_frames(video: Path) -> int:
  out = subprocess.run(
    ["ffprobe", "-v", "error", "-select_streams", "v:0", "-count_packets",
     "-show_entries", "stream=nb_read_packets", "-of", "csv=p=0", str(video)],
    capture_output=True, text=True, check=True).stdout.strip()
  return int(out.split(",")[0])


def decode_rgb(video: Path, max_frames: int | None, w: int = 512, h: int = 320) -> np.ndarray:
  cmd = ["ffmpeg", "-v", "error", "-i", str(video), "-vf", f"scale={w}:{h}", "-pix_fmt", "rgb24", "-f", "rawvideo"]
  if max_frames:
    cmd += ["-frames:v", str(max_frames)]
  cmd.append("-")
  raw = subprocess.run(cmd, stdout=subprocess.PIPE, check=True).stdout
  n = len(raw) // (w * h * 3)
  return np.frombuffer(raw[: n * w * h * 3], dtype=np.uint8).reshape(n, h, w, 3)


def ego_history(positions: np.ndarray, orientations: np.ndarray, times: np.ndarray, idx: int) -> tuple[np.ndarray, np.ndarray]:
  """16 history steps at 0.1 s ending at frame idx, in the ego frame at idx (x forward, y left in Alpamayo? ).

  comma2k19 device frame: +x forward, +y right, +z down. Alpamayo uses the ego frame at t0 with
  +x forward, +y left, +z up (FLU), so y and z are flipped.
  """
  t0 = float(times[idx])
  ts = t0 - HIST_DT * np.arange(HIST_STEPS - 1, -1, -1)
  ts = np.clip(ts, times[0], times[-1])
  p = np.stack([np.interp(ts, times, positions[:, c]) for c in range(3)], axis=-1)
  r0 = _quat_wxyz_to_rot(orientations[idx])
  local = r0.inv().apply(p - positions[idx])
  local = local * np.array([1.0, -1.0, -1.0])
  nearest = np.clip(np.searchsorted(times, ts), 0, len(times) - 1)
  rel = (r0.inv() * _quat_wxyz_to_rot(orientations[nearest])).as_matrix()
  flip = np.diag([1.0, -1.0, -1.0])
  rel = np.einsum("ij,njk,kl->nil", flip, rel, flip)
  return local.astype(np.float32), rel.astype(np.float32)


def load_model(model_id: str, four_bit: bool):
  try:
    import torch
    from alpamayo_r1.models.alpamayo_r1 import AlpamayoR1
    from alpamayo_r1 import helper
  except Exception as e:  # noqa: BLE001
    raise TeacherUnavailable(f"alpamayo_r1 / torch not importable: {e}") from e
  if not torch.cuda.is_available():
    raise TeacherUnavailable("CUDA GPU not available")
  kwargs: dict = {"dtype": torch.bfloat16}
  if four_bit:
    try:
      from transformers import BitsAndBytesConfig
      kwargs["quantization_config"] = BitsAndBytesConfig(
        load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16)
    except Exception as e:  # noqa: BLE001
      print(f"[alpamayo] bitsandbytes unavailable ({e}); loading bf16")
      four_bit = False
  try:
    model = AlpamayoR1.from_pretrained(model_id, **kwargs)
    if not four_bit:
      model = model.to("cuda")
  except Exception as e:  # noqa: BLE001
    if four_bit:
      print(f"[alpamayo] 4-bit load failed ({e}); retrying in bf16")
      try:
        model = AlpamayoR1.from_pretrained(model_id, dtype=torch.bfloat16).to("cuda")
      except Exception as e2:  # noqa: BLE001
        raise TeacherUnavailable(f"model load failed: {e2}") from e2
    else:
      raise TeacherUnavailable(f"model load failed: {e}") from e
  model.eval()
  processor = helper.get_processor(model.tokenizer)
  return model, processor, helper


def label(args: argparse.Namespace) -> Path:
  import torch

  cache = np.load(args.feature_cache, allow_pickle=False)
  n_cache = len(cache["segment_id"])
  extra = [Path(d) for d in (args.extra_dir or []) if Path(d).exists()]
  order = extraction_order(Path(args.comma2k19_dir), args.max_frames, args.frame_stride, extra)
  if len(order) != n_cache:
    raise RuntimeError(f"extraction order mismatch: {len(order)} frames vs cache {n_cache}")

  model, processor, helper = load_model(args.model_id, not args.bf16)

  key_positions = list(range(0, len(order), max(1, args.keyframe_stride)))
  if args.max_keyframes and len(key_positions) > args.max_keyframes:
    sel = np.linspace(0, len(key_positions) - 1, args.max_keyframes).round().astype(int)
    key_positions = [key_positions[i] for i in sorted(set(sel.tolist()))]
  print(f"[alpamayo] labeling {len(key_positions)} keyframes of {len(order)} extracted frames")

  plans_k: dict[int, np.ndarray] = {}
  acts_k: dict[int, np.ndarray] = {}
  agree_k: dict[int, float] = {}
  seg_cache: dict[Path, tuple] = {}
  t_start = time.time()
  n_fail = 0
  for j, pos in enumerate(key_positions):
    seg, idx = order[pos]
    if seg not in seg_cache:
      if len(seg_cache) > 2:
        seg_cache.pop(next(iter(seg_cache)))
      gp = seg / "global_pose"
      seg_cache[seg] = (decode_rgb(seg / "video.hevc", args.max_frames), np.load(gp / "frame_positions"),
                        np.load(gp / "frame_orientations"), np.load(gp / "frame_times"))
    rgb, positions, orientations, times = seg_cache[seg]
    try:
      # 4 frames at 10 Hz ending at idx (comma2k19 is 20 fps -> every 2nd frame)
      fidx = [max(0, idx - 2 * k) for k in (3, 2, 1, 0)]
      frames = torch.from_numpy(rgb[fidx].copy()).permute(0, 3, 1, 2)
      messages = helper.create_message(frames)
      inputs = processor.apply_chat_template(messages, tokenize=True, add_generation_prompt=False,
                                             continue_final_message=True, return_dict=True, return_tensors="pt")
      hx, hr = ego_history(positions, orientations, times, idx)
      model_inputs = helper.to_device({
        "tokenized_data": inputs,
        "ego_history_xyz": torch.from_numpy(hx)[None, None],
        "ego_history_rot": torch.from_numpy(hr)[None, None],
      }, "cuda")
      with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        pred_xyz, _pred_rot, _extra = model.sample_trajectories_from_data_with_vlm_rollout(
          data=model_inputs, top_p=0.98, temperature=0.6, num_traj_samples=args.samples, max_generation_length=256)
      traj = pred_xyz.float().cpu().numpy()[0, 0]  # [samples, 64, 3]
      traj = np.median(traj, axis=0) if traj.ndim == 3 else traj
      traj_frd = traj * np.array([1.0, -1.0, -1.0])  # FLU -> FRD (openpilot: y right, z down)
      wp_t = ALPAMAYO_DT * np.arange(1, len(traj_frd) + 1)
      traj_frd = np.concatenate([np.zeros((1, 3), dtype=traj_frd.dtype), traj_frd], axis=0)
      wp_t = np.concatenate([[0.0], wp_t])
      plan, action = waypoints_to_openpilot_plan(traj_frd, wp_t)
      plans_k[pos] = plan
      acts_k[pos] = action
      gt = cache["target_plan"][pos]
      near = T_IDXS <= 3.0
      agree_k[pos] = float(np.exp(-np.mean(np.abs(plan[near, 1] - gt[near, 1])) / 1.5))
    except torch.cuda.OutOfMemoryError as e:
      raise TeacherUnavailable(f"CUDA OOM during Alpamayo inference: {e}") from e
    except Exception as e:  # noqa: BLE001
      n_fail += 1
      if n_fail > max(3, len(key_positions) // 10) and not plans_k:
        raise TeacherUnavailable(f"Alpamayo inference failing repeatedly: {e}") from e
      print(f"[alpamayo] keyframe {pos} failed: {e}")
    if (j + 1) % 20 == 0 or j + 1 == len(key_positions):
      el = time.time() - t_start
      print(f"[alpamayo] {j + 1}/{len(key_positions)} keyframes, {el:.0f}s elapsed, "
            f"ETA {el / (j + 1) * (len(key_positions) - j - 1):.0f}s", flush=True)

  if not plans_k:
    raise TeacherUnavailable("no keyframes labeled")

  # Interpolate keyframe labels across all extracted frames; frames outside labeled range
  # or far from any keyframe fall back to ground truth with low teacher weight.
  ks = np.array(sorted(plans_k))
  gt_plan = cache["target_plan"].astype(np.float32)
  gt_act = cache["target_action"].astype(np.float32)
  t_plan = gt_plan.copy()
  t_act = gt_act.copy()
  conf = np.full(len(order), 0.0, dtype=np.float32)
  kp = np.stack([plans_k[k] for k in ks])
  ka = np.stack([acts_k[k] for k in ks])
  kc = np.array([agree_k[k] for k in ks], dtype=np.float32)
  seg_of = [str(s) for s, _ in order]
  for i in range(len(order)):
    right = int(np.searchsorted(ks, i))
    left = max(0, right - 1)
    right = min(right, len(ks) - 1)
    kl, kr = ks[left], ks[right]
    if seg_of[kl] != seg_of[i] or seg_of[kr] != seg_of[i]:
      continue
    w = 0.0 if kr == kl else (i - kl) / (kr - kl)
    t_plan[i] = (1 - w) * kp[left] + w * kp[right]
    t_act[i] = (1 - w) * ka[left] + w * ka[right]
    conf[i] = float(np.clip((1 - w) * kc[left] + w * kc[right], 0.05, 1.0))

  pack = TeacherLabelPack(teacher_name=f"alpamayo:{args.model_id}", teacher_plan=t_plan.astype(np.float32),
                          teacher_action=t_act.astype(np.float32), teacher_confidence=conf)
  save_teacher_pack(pack, Path(args.output))
  print(f"[alpamayo] saved {args.output}: labeled={len(plans_k)} keyframes, "
        f"frames_with_teacher={(conf > 0).mean():.2%}, mean_conf={conf[conf > 0].mean() if (conf > 0).any() else 0:.3f}")
  return Path(args.output)


def main() -> None:
  ap = argparse.ArgumentParser(description="Alpamayo-R1-10B offline teacher labeling.")
  ap.add_argument("--feature-cache", type=Path, required=True)
  ap.add_argument("--comma2k19-dir", type=Path, required=True)
  ap.add_argument("--extra-dir", action="append", default=[])
  ap.add_argument("--max-frames", type=int, default=1200)
  ap.add_argument("--frame-stride", type=int, default=2)
  ap.add_argument("--keyframe-stride", type=int, default=10, help="Label every N extracted frames.")
  ap.add_argument("--max-keyframes", type=int, default=0, help="Cap keyframes (0 = no cap).")
  ap.add_argument("--samples", type=int, default=1)
  ap.add_argument("--model-id", default="nvidia/Alpamayo-R1-10B")
  ap.add_argument("--bf16", action="store_true", help="Load bf16 instead of 4-bit.")
  ap.add_argument("--output", type=Path, required=True)
  args = ap.parse_args()
  try:
    label(args)
  except TeacherUnavailable as e:
    print(f"[alpamayo] UNAVAILABLE: {e}", file=sys.stderr)
    sys.exit(EXIT_UNAVAILABLE)


if __name__ == "__main__":
  main()
